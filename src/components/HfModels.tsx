import { useEffect, useRef, useState } from "react";
import { Download, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { formatBytes } from "../lib/logic";
import { toastError, toastInfo } from "../lib/store";
import type { InstallStatus, ModelProfile } from "../lib/types";

/** Settings → Models (admins): models added from Hugging Face links, offered to every user.
 * `onChanged` reloads the model list after one is added or removed. */
export function HfModels({ profiles, onChanged }: { profiles: ModelProfile[]; onChanged: () => void }) {
  const [name, setName] = useState("");
  const [diffusion, setDiffusion] = useState("");
  const [vae, setVae] = useState("");
  const [textEncoder, setTextEncoder] = useState("");
  const [vision, setVision] = useState("");
  const [busy, setBusy] = useState(false);
  const [install, setInstall] = useState<InstallStatus | null>(null);
  const [adding, setAdding] = useState("");
  const alive = useRef(true);
  const added = profiles.filter((p) => p.id.startsWith("hf-"));

  // Follows a download until it ends (also one started before Settings was opened).
  const follow = async () => {
    setBusy(true);
    try {
      for (;;) {
        const st = await api.hfStatus();
        if (!alive.current) return;
        setAdding(st.add.name);
        setInstall(st.install);
        if (!st.add.running) {
          if (st.add.profile) {
            toastInfo(t("hf.added", { name: st.add.name }));
            setName("");
            setDiffusion("");
            setVae("");
            setTextEncoder("");
            setVision("");
          } else if (st.add.error) {
            const failed = st.install.items.find((i) => i.state === "failed");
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
      }
    }
  };

  useEffect(() => {
    alive.current = true;
    api.hfStatus().then(
      (st) => {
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
      await api.addHfModel({ name: name.trim(), diffusion: diffusion.trim(), vae: vae.trim() || undefined, text_encoder: textEncoder.trim() || undefined, vision_projector: vision.trim() || undefined });
    } catch (e) {
      setBusy(false);
      toastError(e);
      return;
    }
    follow();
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

  const total = install?.items.reduce((a, i) => a + i.size, 0) ?? 0;
  const received = install?.items.reduce((a, i) => a + i.received, 0) ?? 0;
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
              <button className="btn" disabled={busy} onClick={() => remove(p)}>
                <Trash2 size={14} /> {t("common.remove")}
              </button>
            </li>
          ))}
        </ul>
      )}
      <label className="field">
        <span>{t("hf.name")}</span>
        <input className="input" type="text" value={name} disabled={busy} maxLength={80} onChange={(e) => setName(e.target.value)} placeholder={t("hf.namePlaceholder")} />
      </label>
      {link(t("hf.diffusion"), diffusion, setDiffusion)}
      <details className="hf-more">
        <summary>{t("hf.moreFiles")}</summary>
        {link(t("hf.vae"), vae, setVae)}
        {link(t("hf.textEncoder"), textEncoder, setTextEncoder)}
        {link(t("hf.visionProjector"), vision, setVision)}
      </details>
      {busy && install && total > 0 ? (
        <div className="hf-progress">
          <span className="muted">{t("hf.downloading", { name: adding, done: formatBytes(received), total: formatBytes(total) })}</span>
          <div className="progress">
            <i style={{ width: `${(received / total) * 100}%` }} />
          </div>
          <button className="btn" onClick={() => api.cancelInstall().catch(toastError)}>
            {t("common.cancel")}
          </button>
        </div>
      ) : (
        <button className="btn primary" disabled={busy || !name.trim() || !diffusion.trim()} onClick={add}>
          <Download size={15} /> {busy ? t("hf.checking") : t("hf.add")}
        </button>
      )}
    </div>
  );
}
