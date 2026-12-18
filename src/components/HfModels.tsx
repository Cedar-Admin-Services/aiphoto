import { useEffect, useRef, useState } from "react";
import { Download, KeyRound, Layers, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { formatBytes, isHfRepoLink, modelSteps, parseSteps } from "../lib/logic";
import { refreshLoras, toastError, toastInfo, useStore } from "../lib/store";
import type { HfAddStatus, InstallStatus, ModelProfile } from "../lib/types";

/** Settings → Models (admins): models added from Hugging Face links, offered to every user.
 * `onChanged` reloads the model list after one is added or removed. */
/** Steps for one model: empty is the model's own count (shown as the placeholder). */
export function StepsField(props: { value: number | null; own: number; onChange: (steps: number | null) => void }) {
  const [v, setV] = useState(props.value?.toString() ?? "");
  useEffect(() => setV(props.value?.toString() ?? ""), [props.value]);
  const commit = () => {
    const n = parseSteps(v);
    const steps = n === props.own ? null : n;
    setV(steps?.toString() ?? "");
    if (steps !== props.value) props.onChange(steps);
  };
  return (
    <input
      className="input steps-input"
      type="number"
      min={1}
      max={100}
      step={1}
      inputMode="numeric"
      aria-label={t("settings.steps")}
      title={t("settings.stepsHelp")}
      placeholder={String(props.own)}
      value={v}
      onChange={(e) => setV(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}

export function HfModels({ profiles, onChanged, onLoras }: { profiles: ModelProfile[]; onChanged: () => void; onLoras: (id: string) => void }) {
  const loras = useStore((s) => s.loras);
  const [name, setName] = useState("");
  const [diffusion, setDiffusion] = useState("");
  const [vae, setVae] = useState("");
  const [textEncoder, setTextEncoder] = useState("");
  const [vision, setVision] = useState("");
  const [busy, setBusy] = useState(false);
  const [install, setInstall] = useState<InstallStatus | null>(null);
  const [status, setStatus] = useState<HfAddStatus | null>(null);
  const [hasToken, setHasToken] = useState(false);
  const [token, setToken] = useState("");
  const alive = useRef(true);
  const added = profiles.filter((p) => p.id.startsWith("hf-"));
  const repo = isHfRepoLink(diffusion);

  // Follows a download until it ends (also one started before Settings was opened).
  const follow = async () => {
    setBusy(true);
    try {
      for (;;) {
        const st = await api.hfStatus();
        if (!alive.current) return;
        setStatus(st.add);
        setInstall(st.install);
        if (!st.add.running) {
          if (st.add.profile) {
            toastInfo(t("hf.added", { name: st.add.name }));
            setName("");
            setDiffusion("");
            setVae("");
            setTextEncoder("");
            setVision("");
          } else if (st.add.error === "Stopped.") {
            toastInfo(t("hf.stopped", { name: st.add.name }));
          } else if (st.add.error) {
            const failed = st.add.stage === "download" ? st.install.items.find((i) => i.state === "failed") : undefined;
            toastError(new Error(t("hf.failed", { name: st.add.name, error: failed?.error ?? st.add.error })));
          }
          onChanged();
          return;
        }
        await new Promise((r) => window.setTimeout(r, 1000));
      }
    } catch (e) {
      toastError(e);
    } finally {
      if (alive.current) {
        setBusy(false);
        setInstall(null);
        setStatus(null);
      }
    }
  };

  useEffect(() => {
    alive.current = true;
    refreshLoras();
    api.hfStatus().then(
      (st) => {
        setHasToken(st.hasToken);
        if (st.add.running) follow();
      },
      () => {},
    );
    return () => {
      alive.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const add = async () => {
    setBusy(true);
    try {
      const other = (v: string) => (repo ? undefined : v.trim() || undefined);
      await api.addHfModel({ name: name.trim(), diffusion: diffusion.trim(), vae: other(vae), text_encoder: other(textEncoder), vision_projector: other(vision) });
    } catch (e) {
      setBusy(false);
      toastError(e);
      return;
    }
    follow();
  };

  const saveToken = async (value: string | null) => {
    try {
      const st = await api.setHfToken(value);
      setHasToken(st.hasToken);
      setToken("");
    } catch (e) {
      toastError(e);
    }
  };

  const remove = async (p: ModelProfile) => {
    if (!window.confirm(t("hf.removeConfirm", { name: p.displayName }))) return;
    try {
      await api.removeHfModel(p.id);
      toastInfo(t("hf.removed", { name: p.displayName }));
      onChanged();
    } catch (e) {
      toastError(e);
    }
  };

  // Saved at once, on top of the stored settings (like the LoRA list), not with Save.
  const saveSteps = async (id: string, steps: number | null) => {
    try {
      const c = await api.config();
      await api.saveConfig({ ...c, profiles: c.profiles.map((q) => (q.id === id ? { ...q, steps } : q)) });
      toastInfo(t("settings.stepsSaved"));
    } catch (e) {
      toastError(e);
    }
    onChanged();
  };

  const total = install?.items.reduce((a, i) => a + i.size, 0) ?? 0;
  const received = install?.items.reduce((a, i) => a + i.received, 0) ?? 0;
  const adding = status?.name ?? "";
  const converting = status?.stage === "convert";
  const progress = converting
    ? { text: status.convert_total ? t("hf.converting", { name: adding, quant: status.quant ?? "", done: status.convert_done, total: status.convert_total }) : t("hf.preparing", { name: adding }), share: status.convert_total ? status.convert_done / status.convert_total : 0 }
    : total > 0
      ? { text: t("hf.downloading", { name: adding, done: formatBytes(received), total: formatBytes(total) }), share: received / total }
      : null;
  const link = (label: string, value: string, setValue: (v: string) => void) => (
    <label className="field">
      <span>{label}</span>
      <input className="input" type="url" value={value} disabled={busy} onChange={(e) => setValue(e.target.value)} placeholder="https://huggingface.co/…" spellCheck={false} />
    </label>
  );

  return (
    <div className="setting-card hf-models">
      <div className="setting-card-text">
        <strong>{t("hf.title")}</strong>
        <span className="muted">{t("hf.text")}</span>
      </div>
      {added.length > 0 && (
        <ul className="hf-list">
          {added.map((p) => (
            <li key={p.id}>
              <span className="hf-name">{p.displayName}</span>
              <span className="hf-steps">
                <span className="muted">{t("settings.steps")}</span>
                <StepsField value={p.steps ?? null} own={modelSteps(p)} onChange={(steps) => saveSteps(p.id, steps)} />
              </span>
              <button className="btn" onClick={() => onLoras(p.id)}>
                <Layers size={14} /> {t("hf.loras", { count: loras.filter((l) => l.model === p.id).length })}
              </button>
              <button className="icon-btn" disabled={busy} onClick={() => remove(p)} aria-label={t("common.remove")} title={t("common.remove")}>
                <Trash2 size={16} />
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="field hf-token">
        <span>{t("hf.token")}</span>
        {hasToken ? (
          <div className="hf-token-row">
            <span className="muted">
              <KeyRound size={14} /> {t("hf.tokenSaved")}
            </span>
            <button className="btn" disabled={busy} onClick={() => saveToken(null)}>
              {t("hf.tokenRemove")}
            </button>
          </div>
        ) : (
          <div className="hf-token-row">
            <input className="input" type="password" value={token} disabled={busy} autoComplete="off" spellCheck={false} placeholder="hf_…" onChange={(e) => setToken(e.target.value)} />
            <button className="btn" disabled={busy || !token.trim()} onClick={() => saveToken(token.trim())}>
              {t("hf.tokenSave")}
            </button>
          </div>
        )}
        <span className="muted">{t("hf.tokenHelp")}</span>
      </div>
      {link(t("hf.diffusion"), diffusion, setDiffusion)}
      <label className="field">
        <span>{t("hf.name")}</span>
        <input className="input" type="text" value={name} disabled={busy} maxLength={80} onChange={(e) => setName(e.target.value)} placeholder={repo ? t("hf.nameFromRepo") : t("hf.namePlaceholder")} />
      </label>
      {!repo && (
        <details className="hf-more">
          <summary>{t("hf.moreFiles")}</summary>
          {link(t("hf.vae"), vae, setVae)}
          {link(t("hf.textEncoder"), textEncoder, setTextEncoder)}
          {link(t("hf.visionProjector"), vision, setVision)}
        </details>
      )}
      {busy && status?.license && (
        <span className="hf-license">
          {t("hf.license", { name: adding })}{" "}
          <a href={status.license} target="_blank" rel="noreferrer">
            {t("hf.licenseLink")}
          </a>
        </span>
      )}
      {busy && progress ? (
        <div className="hf-progress">
          <span className="muted">{progress.text}</span>
          <div className="progress">
            <i style={{ width: `${progress.share * 100}%` }} />
          </div>
          <button className="btn" onClick={() => api.cancelHf().catch(toastError)}>
            {t("common.cancel")}
          </button>
        </div>
      ) : (
        <button className="btn primary" disabled={busy || (!name.trim() && !repo) || !diffusion.trim()} onClick={add}>
          <Download size={15} /> {busy ? t("hf.checking") : t("hf.add")}
        </button>
      )}
    </div>
  );
}
