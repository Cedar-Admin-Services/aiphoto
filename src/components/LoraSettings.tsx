import { CircleAlert, Download, Paperclip, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { formatBytes, MAX_LORAS } from "../lib/logic";
import { native } from "../lib/native";
import { t } from "../lib/i18n";
import { inBrowser } from "../lib/platform";
import { refreshLoras, toastError, toastInfo, useStore } from "../lib/store";
import type { LoraHfStatus, LoraItem, ModelProfile } from "../lib/types";
import { Switch } from "./ui";

type Patch = Parameters<typeof api.updateLora>[1];

async function update(id: string, patch: Patch) {
  try {
    await api.updateLora(id, patch);
  } catch (e) {
    toastError(e);
  }
  refreshLoras();
}

/** A text field saved when it loses focus (or on Enter). */
function BlurField(props: { value: string; placeholder?: string; label: string; onSave: (v: string) => void }) {
  const [v, setV] = useState(props.value);
  useEffect(() => setV(props.value), [props.value]);
  return (
    <input
      className="input"
      type="text"
      spellCheck={false}
      aria-label={props.label}
      placeholder={props.placeholder}
      value={v}
      onChange={(e) => setV(e.target.value)}
      onBlur={() => v !== props.value && props.onSave(v)}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}

function LoraRow({ l }: { l: LoraItem }) {
  const [weight, setWeight] = useState(l.weight);
  useEffect(() => setWeight(l.weight), [l.weight]);
  const timer = useRef<number | undefined>(undefined);
  const setStrength = (w: number) => {
    setWeight(w);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => update(l.id, { weight: w }), 400);
  };
  const remove = async () => {
    if (!(await native.confirm(t("lora.removeConfirm", { name: l.name }), t("lora.removeTitle")))) return;
    try {
      await api.removeLora(l.id);
    } catch (e) {
      toastError(e);
    }
    refreshLoras();
  };
  return (
    <div className="lora-card">
      <div className="lora-head">
        <BlurField label={t("lora.name")} value={l.name} onSave={(name) => update(l.id, { name })} />
        <button className="icon-btn" onClick={remove} title={t("common.remove")} aria-label={t("lora.removeNamed", { name: l.name })}>
          <Trash2 size={16} />
        </button>
      </div>
      {!l.available && (
        <span className="lora-warn">
          <CircleAlert size={13} /> {t("lora.missingCopy")}
        </span>
      )}
      {l.warning && (
        <span className="lora-warn">
          <CircleAlert size={13} /> {l.warning}
        </span>
      )}
      <label className="field-row">
        <span>{t("lora.strength")}</span>
        <span className="lora-strength">
          <input type="range" min={0} max={2} step={0.05} value={weight} onChange={(e) => setStrength(Number(e.target.value))} aria-label={t("lora.strength")} />
          <span className="muted">{t("lora.strengthPercent", { percent: Math.round(weight * 100) })}</span>
        </span>
      </label>
      <label className="field">
        <span>{t("lora.triggerWordsHint")}</span>
        <BlurField label={t("lora.triggerWords")} placeholder={t("lora.triggerWordsNone")} value={l.triggerWords} onSave={(triggerWords) => update(l.id, { triggerWords })} />
      </label>
      <div className="field-row">
        <span>{t("lora.onByDefaultNewProjects")}</span>
        <Switch on={l.onByDefault} label={t("lora.onByDefault")} onChange={(onByDefault) => update(l.id, { onByDefault })} />
      </div>
      <span className="muted lora-meta">
        {[...l.notes, t("lora.sizeFrom", { size: formatBytes(l.size), source: l.source })].join(" ")}
      </span>
    </div>
  );
}

const loadedToast = (l: LoraItem) => toastInfo(l.warning ? t("lora.loadedWithWarning", { name: l.name }) : t("lora.loaded", { name: l.name }));

/** One model's LoRAs, and the ways to add one: a file (sent from the page, so it also works in a
 * browser; the desktop app picks it on disk) or a Hugging Face link. */
function ModelLoras(props: { profile: ModelProfile; loras: LoraItem[]; download: LoraHfStatus | null; onDownload: (link: string) => Promise<boolean> }) {
  const { profile, loras, download } = props;
  const [busy, setBusy] = useState(false);
  const [link, setLink] = useState("");
  const file = useRef<HTMLInputElement>(null);
  const run = async (add: () => Promise<LoraItem>) => {
    setBusy(true);
    try {
      loadedToast(await add());
    } catch (e) {
      toastError(e);
    } finally {
      setBusy(false);
      refreshLoras();
    }
  };
  const attach = async () => {
    if (inBrowser) return file.current?.click();
    const path = await native.pickFile(["safetensors"], undefined, "LoRA");
    if (path) run(() => api.addLora(path, profile.id));
  };
  const sent = (f: File | undefined) => {
    if (file.current) file.current.value = "";
    if (f) run(() => api.uploadLora(f, profile.id));
  };
  const mine = download?.add.running && download.add.model === profile.id ? download : null;
  const items = mine?.install?.items ?? [];
  const total = items.reduce((a, i) => a + i.size, 0);
  const received = items.reduce((a, i) => a + i.received, 0);
  return (
    <div className="setting-card lora-model" id={`lora-model-${profile.id}`}>
      <div className="setting-card-text">
        <strong>{profile.displayName}</strong>
        {loras.length === 0 && <span className="muted">{t("lora.modelNone")}</span>}
      </div>
      {loras.map((l) => (
        <LoraRow key={l.id} l={l} />
      ))}
      {mine ? (
        <div className="hf-progress">
          <span className="muted">{total > 0 && received < total ? t("lora.downloading", { name: mine.add.name, done: formatBytes(received), total: formatBytes(total) }) : t("lora.checkingName", { name: mine.add.name })}</span>
          <div className="progress">
            <i style={{ width: `${total ? (received / total) * 100 : 0}%` }} />
          </div>
          <button className="btn" onClick={() => api.cancelLoraHf().catch(toastError)}>
            {t("common.cancel")}
          </button>
        </div>
      ) : (
        <div className="lora-add">
          <button className="btn" disabled={busy} onClick={attach}>
            <Paperclip size={15} /> {busy ? t("lora.checking") : t("lora.attach")}
          </button>
          <input ref={file} type="file" accept=".safetensors" hidden onChange={(e) => sent(e.target.files?.[0])} />
          <input
            className="input"
            type="url"
            value={link}
            disabled={busy || !!download?.add.running}
            spellCheck={false}
            aria-label={t("lora.hfLink")}
            placeholder={t("lora.hfPlaceholder")}
            onChange={(e) => setLink(e.target.value)}
          />
          <button className="btn" disabled={busy || !link.trim() || !!download?.add.running} onClick={async () => (await props.onDownload(link.trim())) && setLink("")}>
            <Download size={15} /> {t("lora.download")}
          </button>
        </div>
      )}
    </div>
  );
}

/** Settings → LoRA: the user's own LoRA files, by the model each one is for. */
export function LoraSettings({ focus }: { focus?: string }) {
  const loras = useStore((s) => s.loras);
  const [profiles, setProfiles] = useState<ModelProfile[]>([]);
  // Opened from a model's LoRAs button (Settings → Models): its section, once the models are shown.
  useEffect(() => {
    if (!focus || !profiles.length) return;
    // After the tab's own layout settles (a smooth scroll started earlier was cut short).
    const timer = window.setTimeout(() => document.getElementById(`lora-model-${focus}`)?.scrollIntoView({ block: "start" }), 250);
    return () => window.clearTimeout(timer);
  }, [focus, profiles]);
  const [download, setDownload] = useState<LoraHfStatus | null>(null);
  const alive = useRef(true);

  // Follows a download until it is loaded or fails (also one started before Settings was opened).
  const follow = async () => {
    try {
      for (;;) {
        const st = await api.loraHfStatus();
        if (!alive.current) return;
        setDownload(st);
        if (!st.add.running) {
          if (st.add.added) toastInfo(t("lora.loaded", { name: st.add.name }));
          else if (st.add.error === "Stopped.") toastInfo(t("lora.stopped", { name: st.add.name }));
          else if (st.add.error) toastError(new Error(t("lora.downloadFailed", { name: st.add.name, error: st.add.error })));
          refreshLoras();
          setDownload(null);
          return;
        }
        await new Promise((r) => window.setTimeout(r, 1000));
      }
    } catch (e) {
      toastError(e);
      if (alive.current) setDownload(null);
    }
  };

  useEffect(() => {
    alive.current = true;
    refreshLoras();
    api.config().then((c) => alive.current && setProfiles(c.profiles), () => {});
    api.loraHfStatus().then((st) => {
      if (st.add.running) follow();
    }, () => {});
    return () => {
      alive.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const startDownload = async (link: string, model: string) => {
    try {
      setDownload(await api.addLoraFromHf(link, model));
    } catch (e) {
      toastError(e);
      return false;
    }
    follow();
    return true;
  };

  const known = new Set(profiles.map((p) => p.id));
  const unassigned = loras.filter((l) => !l.model || (profiles.length > 0 && !known.has(l.model)));
  return (
    <>
      <div className="setting-card">
        <div className="setting-card-text">
          <strong>{t("lora.title")}</strong>
          <span className="muted">{t("lora.intro", { max: MAX_LORAS })}</span>
        </div>
      </div>
      <span className="muted">{t("lora.betaNote")}</span>
      <span className="muted">{t("lora.turboNote")}</span>
      {profiles.map((p) => (
        <ModelLoras key={p.id} profile={p} loras={loras.filter((l) => l.model === p.id)} download={download} onDownload={(link) => startDownload(link, p.id)} />
      ))}
      {unassigned.length > 0 && (
        <div className="setting-card lora-model">
          <div className="setting-card-text">
            <strong>{t("lora.anyModel")}</strong>
          </div>
          {unassigned.map((l) => (
            <LoraRow key={l.id} l={l} />
          ))}
        </div>
      )}
    </>
  );
}
