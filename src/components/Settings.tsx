import { Activity, BookOpen, Copy, Cpu, FolderOpen, HardDrive, Layers, MonitorSmartphone, RefreshCw, RotateCcw, Settings2, Trash2, UserRound, Users as UsersIcon, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";
import { api, isAdmin, myModel } from "../lib/api";
import { HfModels } from "./HfModels";
import { AccountSettings, UsersSettings } from "./Users";
import { native } from "../lib/native";
import { inBrowser } from "../lib/platform";
import { chooseModel, getState, refreshStatus, setState, startTour, toastError, toastInfo, useStore } from "../lib/store";
import { formatBytes, macBenchProgress, modelSteps, parseSteps } from "../lib/logic";
import { setThemeChoice, themeChoice, type ThemeChoice } from "../lib/theme";
import { LANGUAGES, langChoice, setLangChoice, systemLang, t, type LangChoice } from "../lib/i18n";
import { LoraSettings } from "./LoraSettings";
import { SkillSettings } from "./SkillSettings";
import { RemoteAccess } from "./RemoteAccess";
import { UpscalerControls } from "./Upscalers";
import { WHATS_NEW_VERSION } from "./WhatsNew";
import type { AppConfig, Check, EnhancerDefaults, EnhancerPrompts, MacBenchState, SetupReport, TextEncoderPlacement } from "../lib/types";
import { IconButton, Seg, Switch } from "./ui";
import { autoCheckEnabled, checkForUpdate } from "../lib/updates";

/** Where testers paste their Mac engine bench report. */
const BENCH_DISCUSSION_URL = "https://github.com/GabrieleLozupone/kokon/discussions/43";

type Tab = "general" | "models" | "lora" | "skills" | "performance" | "devices" | "users" | "account" | "diagnostics";
const TABS: Tab[] = ["general", "models", "lora", "skills", "performance", "devices", "users", "account", "diagnostics"];

/** A folder or file on the computer running Kokon. A browser has no picker for that computer's
 * disk: an admin types the path, anyone else only sees it. */
function PathField(props: { label: string; value: string; onChange: (v: string) => void; folder?: boolean; extensions?: string[]; open?: boolean }) {
  if (inBrowser && !isAdmin()) {
    return (
      <div className="field">
        <span>{props.label}</span>
        <span className="muted">{t("settings.pathOnServer", { path: props.value || "—" })}</span>
      </div>
    );
  }
  if (inBrowser) {
    return (
      <label className="field">
        <span>{props.label}</span>
        <input className="input" type="text" value={props.value} onChange={(e) => props.onChange(e.target.value)} spellCheck={false} />
      </label>
    );
  }
  return (
    <label className="field">
      <span>{props.label}</span>
      <div className="path-row">
        <input className="input" type="text" value={props.value} onChange={(e) => props.onChange(e.target.value)} spellCheck={false} />
        <button
          className="btn"
          onClick={async () => {
            const p = props.folder ? await native.pickFolder(props.value) : await native.pickFile(props.extensions ?? ["gguf", "safetensors"], props.value);
            if (p) props.onChange(p);
          }}
        >
          {t("settings.browse")}
        </button>
        {props.open && (
          <button className="btn" title={t("settings.openFolder")} onClick={() => native.openFolder(props.value).catch(toastError)}>
            <FolderOpen size={14} /> {t("common.open")}
          </button>
        )}
      </div>
    </label>
  );
}

/** One of the prompt enhancer's instructions: the user's text, or the built-in one ("" saved). */
function EnhancerPrompt(props: { label: string; help: string; value: string; builtin: string | null; max: number; onChange: (v: string) => void }) {
  const custom = props.value.trim() !== "" && props.value.trim() !== props.builtin?.trim();
  return (
    <div className="field">
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <span style={{ flex: 1 }}>
          {props.label} <span className="muted">· {custom ? t("settings.enhancerCustom") : t("settings.enhancerBuiltin")}</span>
        </span>
        <button className="btn" disabled={!custom} onClick={() => props.onChange("")} title={t("settings.restoreDefaultTitle")}>
          <RotateCcw size={13} /> {t("settings.restoreDefault")}
        </button>
      </div>
      <textarea
        className="input"
        rows={9}
        spellCheck={false}
        maxLength={props.max}
        value={props.value || props.builtin || ""}
        placeholder={props.builtin === null ? t("common.loading") : ""}
        onChange={(e) => props.onChange(e.target.value.trim() === props.builtin?.trim() ? "" : e.target.value)}
      />
      <span className="muted">{props.help}</span>
    </div>
  );
}

/** Settings → Performance on a Mac: runs `kokon-engine-mac bench` on this Mac and gives the report to paste on
 * GitHub. `blocked`: why it cannot run with the saved settings. */
function MacBench({ blocked }: { blocked: string | null }) {
  const bench = useStore((s) => s.macBench);
  const [now, setNow] = useState(Date.now());
  const [starting, setStarting] = useState(false);
  useEffect(() => {
    api.macBench().then((b) => setState({ macBench: b }), () => {});
  }, []);
  const running = bench?.state === "running";
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => setNow(Date.now()), 15000);
    return () => window.clearInterval(timer);
  }, [running]);
  const progress = bench && macBenchProgress(bench, now);
  const act = async (f: () => Promise<MacBenchState>) => {
    try {
      setState({ macBench: await f() });
    } catch (e) {
      toastError(e);
    }
  };
  const run = async () => {
    setStarting(true);
    await act(() => api.startMacBench());
    setStarting(false);
  };
  const report = bench?.state === "done" ? bench.report : "";
  return (
    <div className="field">
      <div className="setting-card">
        <div className="setting-card-text">
          <strong>{t("settings.benchTitle")}</strong>
          <span className="muted">{t("settings.benchText")}</span>
        </div>
        {running ? (
          <button className="btn" onClick={() => act(api.cancelMacBench)}>
            <X size={15} /> {t("common.cancel")}
          </button>
        ) : (
          <button className="btn primary" disabled={!!blocked || starting} title={blocked ?? undefined} onClick={run}>
            <Activity size={15} /> {bench?.state === "done" ? t("settings.benchRunAgain") : t("settings.benchRun")}
          </button>
        )}
      </div>
      {progress && (
        <>
          <div className="progress thick">
            <i style={{ width: `${progress.frac * 100}%` }} />
          </div>
          <span className="muted">{progress.text}</span>
        </>
      )}
      {bench?.state === "failed" && (
        <>
          <span className="muted">{bench.error}</span>
          {bench.log && <pre className="diag" style={{ maxHeight: 180 }}>{bench.log}</pre>}
        </>
      )}
      {report && (
        <>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button className="btn" onClick={async () => (await writeText(report), toastInfo(t("settings.reportCopied")))}>
              <Copy size={14} /> {t("settings.copyReport")}
            </button>
            <button className="btn" onClick={() => native.openLink(BENCH_DISCUSSION_URL).catch(toastError)}>
              {t("settings.shareOnGitHub")}
            </button>
          </div>
          <span className="muted">{t("settings.benchPasteHint")}</span>
          <pre className="diag" style={{ maxHeight: 260 }}>{report}</pre>
        </>
      )}
    </div>
  );
}

function Diagnostics() {
  const [text, setText] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const load = async () => {
    setText(null);
    try {
      setText((await api.diagnostics()).text);
    } catch (e) {
      toastError(e);
      setText("");
    }
  };
  useEffect(() => {
    load();
  }, []);
  return (
    <>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {(!inBrowser || window.isSecureContext) && (
          <button className="btn" disabled={!text} onClick={async () => (await (inBrowser ? navigator.clipboard.writeText(text ?? "") : writeText(text ?? "")), toastInfo(t("settings.diagnosticsCopied")))}>
            <Copy size={14} /> {t("common.copy")}
          </button>
        )}
        <button className="btn" onClick={load}>
          <RefreshCw size={14} /> {t("settings.refresh")}
        </button>
        <button
          className="btn"
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            try {
              await api.restartBackend();
              toastInfo(t("settings.serverRestarted"));
              load();
            } catch (e) {
              toastError(e);
            } finally {
              setBusy(false);
              refreshStatus();
            }
          }}
        >
          <RotateCcw size={14} /> {busy ? t("settings.restarting") : t("settings.restartServer")}
        </button>
        {!inBrowser && (
          <button className="btn" onClick={async () => native.openFolder(await native.dataFolder().then((d) => `${d}${d.includes("\\") ? "\\" : "/"}logs`)).catch(toastError)}>
            <FolderOpen size={14} /> {t("settings.logs")}
          </button>
        )}
      </div>
      <pre className="diag">{text ?? t("settings.collecting")}</pre>
    </>
  );
}

/** Steps for one model: empty is the model's own count (shown as the placeholder). */
function StepsField(props: { value: number | null; own: number; onChange: (steps: number | null) => void }) {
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
      placeholder={t("settings.stepsOwn", { n: props.own })}
      value={v}
      onChange={(e) => setV(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}

export function Settings() {
  // Opened on a tab by `openSettings` (e.g. the LoRA badge), else General.
  // Only admins change settings: a user's Settings are their account and this browser's own choices.
  const admin = isAdmin();
  const [tab, setTab] = useState<Tab>(() => {
    const initial = getState().settingsTab as Tab | null;
    if (!admin) return initial === "general" ? "general" : "account";
    return initial && TABS.includes(initial) ? initial : "general";
  });
  useEffect(() => setState({ settingsTab: null }), []);
  // The model whose LoRAs to show, from its button in Settings → Models.
  const [loraFocus, setLoraFocus] = useState<string>();
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  // Opened on a section (e.g. Prompt+ instructions, from the Prompt+ menu): scrolled to once it is drawn.
  const focus = useRef(getState().settingsFocus);
  useEffect(() => {
    if (!focus.current || !cfg) return;
    const el = document.getElementById(`settings-${focus.current}`);
    if (!el) return;
    focus.current = null;
    setState({ settingsFocus: null });
    window.requestAnimationFrame(() => el.scrollIntoView({ block: "start", behavior: "smooth" }));
  }, [cfg, tab]);
  const [devices, setDevices] = useState<[string, string][]>([]);
  const [upscaler, setUpscaler] = useState<Check | null>(null);
  const [legacy, setLegacy] = useState<{ files: string[]; bytes: number } | null>(null);
  const [dirty, setDirty] = useState(false);
  // The model this person makes images with (kept in this browser, applies at once).
  const [mine, setMine] = useState(myModel);
  const [theme, setTheme] = useState(themeChoice);
  const [language, setLanguage] = useState(langChoice);
  const [enhancerDefaults, setEnhancerDefaults] = useState<EnhancerDefaults | null>(null);
  // The model whose Prompt+ instructions are shown ("" = the default model).
  const [plusModel, setPlusModel] = useState("");
  const textGeneration = useStore((s) => s.status?.server.text_generation);

  useEffect(() => {
    api.config().then(setCfg, toastError);
    api.enhancerDefaults().then(setEnhancerDefaults, () => {});
    api.setup().then(
      (r: SetupReport) => {
        setDevices(r.devices);
        setUpscaler(r.checks.find((c) => c.id === "upscaler") ?? null);
      },
      () => {},
    );
  }, []);
  // Upscaler files not in use, keeping the model chosen here even before Save.
  const draftModel = cfg?.upscalerModel;
  useEffect(() => {
    if (draftModel !== undefined) api.legacyUpscalers(draftModel).then(setLegacy, () => {});
  }, [draftModel]);

  const removeLegacy = async () => {
    if (!cfg || !legacy || !window.confirm(t("settings.deleteLegacyConfirm", { size: formatBytes(legacy.bytes), files: legacy.files.join("\n") }))) return;
    try {
      const r = await api.removeLegacyUpscalers(cfg.upscalerModel);
      toastInfo(t("settings.deletedFreed", { size: formatBytes(r.freed_bytes) }));
      api.legacyUpscalers(cfg.upscalerModel).then(setLegacy, () => {});
    } catch (e) {
      toastError(e);
    }
  };

  // Leaving with unsaved changes asks first (people forgot Save): `then` runs after Save or
  // Discard, Cancel stays here.
  const [leaving, setLeaving] = useState<(() => void) | null>(null);
  const leave = (then: () => void) => (dirty ? setLeaving(() => then) : then());
  const close = () => leave(() => setState({ overlay: null }));
  const onEscape = useRef(close);
  onEscape.current = () => (leaving ? setLeaving(null) : close());
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onEscape.current();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (!cfg) return null;
  const profile = cfg.profiles.find((p) => p.id === cfg.activeProfile) ?? cfg.profiles[0];
  // Prompt+'s instructions for one model: its own, else its family's built-in ones.
  const plusProfile = cfg.profiles.find((p) => p.id === plusModel) ?? cfg.profiles.find((p) => p.id === mine) ?? profile;
  const plusOwn = cfg.enhancerModels?.[plusProfile.id] ?? {};
  const plusBuiltin = enhancerDefaults ? (enhancerDefaults.families?.[plusProfile.model] ?? enhancerDefaults) : null;
  const setPlus = (patch: EnhancerPrompts) => set({ enhancerModels: { ...cfg.enhancerModels, [plusProfile.id]: { ...plusOwn, ...patch } } });
  // Apple Silicon (Metal) has unified memory: no VRAM, device picker or CUDA-only options.
  const mac = cfg.gpuBackend === "metal";
  const appVersion = getState().status?.service.version ?? "";
  const set = (patch: Partial<AppConfig>) => {
    setCfg({ ...cfg, ...patch });
    setDirty(true);
  };
  // A model was added or removed on the server: take its list, keep the rest of the draft.
  const reloadProfiles = () =>
    api.config().then(
      (saved) => setCfg((c) => (c ? { ...c, profiles: saved.profiles, activeProfile: saved.profiles.some((p) => p.id === c.activeProfile) ? c.activeProfile : saved.activeProfile } : saved)),
      () => {},
    );
  const chooseMine = (id: string) => {
    chooseModel(id);
    setMine(id);
  };
  // Upscaler options apply at once, like in the Advanced menu: saved on top of the stored
  // settings (other unsaved fields stay a draft) and mirrored in the draft, so Save keeps them.
  const applyNow = async (patch: Partial<AppConfig>) => {
    setCfg((c) => (c ? { ...c, ...patch } : c));
    try {
      const saved = await api.config();
      await api.saveConfig({ ...saved, ...patch });
      api.setup().then((s: SetupReport) => setUpscaler(s.checks.find((c) => c.id === "upscaler") ?? null), () => {});
      refreshStatus();
    } catch (e) {
      toastError(e);
    }
  };

  const save = async (): Promise<boolean> => {
    try {
      const r = await api.saveConfig(cfg);
      setDirty(false);
      api.setup().then((s: SetupReport) => setUpscaler(s.checks.find((c) => c.id === "upscaler") ?? null), () => {});
      toastInfo(r.backend_restart_needed ? t("settings.savedReload") : t("settings.saved"));
      refreshStatus();
      return true;
    } catch (e) {
      toastError(e);
      return false;
    }
  };

  type NavItem = [Tab, string, React.ReactNode];
  const account: NavItem[] = inBrowser ? [["account", t("users.tabAccount"), <UserRound size={16} key="a" />]] : [];
  const nav: NavItem[] = admin
    ? [
        ["general", t("settings.tabGeneral"), <Settings2 size={16} key="g" />],
        ["models", t("settings.tabModels"), <HardDrive size={16} key="m" />],
        ["lora", t("settings.tabLora"), <Layers size={16} key="l" />],
        ["skills", t("settings.tabSkills"), <BookOpen size={16} key="k" />],
        ["performance", t("settings.tabPerformance"), <Cpu size={16} key="p" />],
        // Only the computer running Kokon decides who else can use it.
        ...(inBrowser ? [] : ([["devices", t("settings.tabDevices"), <MonitorSmartphone size={16} key="o" />]] as NavItem[])),
        ["users", t("users.tab"), <UsersIcon size={16} key="u" />],
        ...account,
        ["diagnostics", t("settings.tabDiagnostics"), <Activity size={16} key="d" />],
      ]
    : [...account, ["general", t("settings.tabGeneral"), <Settings2 size={16} key="g" />]];

  return (
    <div className="modal-scrim" onMouseDown={(e) => e.target === e.currentTarget && close()}>
      <div className="modal" role="dialog" aria-label={t("settings.title")}>
        <div className="modal-nav">
          {nav.map(([id, label, icon]) => (
            <button key={id} className={tab === id ? "on" : ""} onClick={() => setTab(id)}>
              {icon} {label}
            </button>
          ))}
          <span style={{ flex: 1 }} />
          {admin && (tab === "general" || tab === "models" || tab === "performance") && (
            <button className="btn primary nav-save" style={{ justifyContent: "center" }} disabled={!dirty} onClick={save}>
              {t("common.save")}
            </button>
          )}
        </div>
        <div className="modal-body">
          <div style={{ display: "flex", alignItems: "center" }}>
            <h3 style={{ flex: 1 }}>{nav.find((n) => n[0] === tab)?.[1]}</h3>
            <IconButton title={t("common.close")} onClick={close}>
              <X size={18} />
            </IconButton>
          </div>

          {tab === "general" && (
            <>
              {cfg.profiles.length > 1 && (
                <>
                  <label className="field-row">
                    <span>{t("settings.myModel")}</span>
                    <select className="select" value={cfg.profiles.some((p) => p.id === mine) ? mine : ""} onChange={(e) => chooseMine(e.target.value)}>
                      <option value="">{t("settings.myModelDefault", { name: (cfg.profiles.find((p) => p.id === cfg.activeProfile) ?? cfg.profiles[0]).displayName })}</option>
                      {cfg.profiles.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.displayName}
                        </option>
                      ))}
                    </select>
                  </label>
                  <span className="muted">{t("settings.myModelHelp")}</span>
                </>
              )}
              {admin && (
                <>
                  <PathField label={t("settings.saveImagesTo")} value={cfg.outputDir} folder open onChange={(v) => set({ outputDir: v })} />
                  <div className="field-row">
                    <span>{t("settings.projectFolders")}</span>
                    <Switch on={!!cfg.projectFolders} onChange={(v) => set({ projectFolders: v })} />
                  </div>
                  <span className="muted" style={{ marginTop: -10 }}>{t("settings.projectFoldersHint")}</span>
                </>
              )}
              <label className="field">
                <span>{t("settings.language")}</span>
                <select className="input" value={language} onChange={(e) => {
                  const v = e.target.value as LangChoice;
                  setLanguage(v);
                  setLangChoice(v);
                }}>
                  <option value="system">{t("settings.languageSystem", { name: LANGUAGES.find((l) => l.code === systemLang())!.name })}</option>
                  {LANGUAGES.map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.name}
                    </option>
                  ))}
                </select>
                <span className="muted">{t("settings.languageHint")}</span>
              </label>
              <div className="field">
                <span>{t("settings.appearance")}</span>
                <Seg<ThemeChoice>
                  value={theme}
                  options={[
                    { value: "system", label: t("settings.themeSystem") },
                    { value: "light", label: t("settings.themeLight") },
                    { value: "dark", label: t("settings.themeDark") },
                  ]}
                  onChange={(v) => (setThemeChoice(v), setTheme(v))}
                />
                <span className="muted">{t("settings.appearanceHint")}</span>
              </div>
              {admin && (
                <>
                  <div className="field-row">
                    <span>{t("settings.keepServerRunning")}</span>
                    <Switch on={cfg.keepServerRunning} onChange={(v) => set({ keepServerRunning: v })} />
                  </div>
                  <span className="muted" style={{ marginTop: -10 }}>{t("settings.keepServerRunningHint")}</span>
                  <label className="field-row">
                    <span>{t("settings.idleUnload")}</span>
                    <input className="input" type="number" min={0} max={1440} style={{ width: 90 }} value={cfg.idleUnloadMinutes} onChange={(e) => set({ idleUnloadMinutes: Math.max(0, Number(e.target.value) || 0) })} />
                  </label>
                  <span className="muted" style={{ marginTop: -10 }}>{t("settings.idleUnloadHint")}</span>
                </>
              )}
              {inBrowser ? (
                <div className="field-row">
                  <span>{t("settings.browserVersion", { version: appVersion })}</span>
                  <button className="btn" onClick={() => api.logout().then(() => location.reload(), toastError)}>
                    {t("settings.signOut")}
                  </button>
                </div>
              ) : (
                <>
                  <div className="field-row">
                    <span>{t("settings.updateCheck")}</span>
                    <Switch on={autoCheckEnabled(cfg.ui)} onChange={(v) => set({ ui: { ...cfg.ui, updateCheck: v } })} />
                  </div>
                  <span className="muted" style={{ marginTop: -10 }}>{t("settings.updateCheckHint")}</span>
                  <div className="field-row">
                    <span>{t("settings.youHave", { version: appVersion })}</span>
                    <button className="btn" onClick={() => checkForUpdate(true)}>
                      {t("settings.checkNow")}
                    </button>
                  </div>
                </>
              )}
              <div className="field-row">
                <span>{t("settings.whatsNew", { version: WHATS_NEW_VERSION })}</span>
                <button className="btn" onClick={() => leave(() => setState({ overlay: "whats-new" }))}>
                  {t("settings.show")}
                </button>
              </div>
              <div className="field-row">
                <span>{t("settings.welcomeScreen")}</span>
                <button className="btn" onClick={() => leave(() => setState({ overlay: "welcome" }))}>
                  {t("settings.show")}
                </button>
              </div>
              <div className="field-row">
                <span>{t("settings.tour")}</span>
                <button className="btn" onClick={() => leave(startTour)}>
                  {t("settings.start")}
                </button>
              </div>

              {admin && (
              <>
              <h4 id="settings-prompt-plus" style={{ margin: "14px 0 0", fontSize: 14, fontWeight: 600, scrollMarginTop: 12 }}>Prompt+</h4>
              <span className="muted" style={{ marginTop: -8 }}>
                {t("settings.promptPlusIntro")}
                {textGeneration === false && ` ${t("settings.promptPlusNoEngine")}`}
              </span>
              <div className="setting-card" style={{ alignItems: "flex-start" }}>
                <span className="muted">{t("settings.promptPlusWarning")}</span>
              </div>
              {enhancerDefaults?.engine_writes !== true && (enhancerDefaults?.writers?.length ?? 0) > 0 && (
                <>
                  <label className="field-row">
                    <span>{t("settings.promptWriter")}</span>
                    <select className="select" value={cfg.promptWriter || enhancerDefaults!.writers![0].id} onChange={(e) => set({ promptWriter: e.target.value === enhancerDefaults!.writers![0].id ? "" : e.target.value })}>
                      {enhancerDefaults!.writers!.map((w) => (
                        <option key={w.id} value={w.id}>
                          {w.label}
                        </option>
                      ))}
                      <option value="off">{t("settings.promptWriterOff")}</option>
                    </select>
                  </label>
                  <span className="muted" style={{ marginTop: -8 }}>
                    {t("settings.promptWriterHelp")}
                  </span>
                  {cfg.promptWriter !== "off" && (
                    <div className="field-row">
                      <span>{t("settings.promptWriterGpu")}</span>
                      <Switch on={cfg.promptWriterGpu ?? true} onChange={(v) => set({ promptWriterGpu: v })} />
                    </div>
                  )}
                </>
              )}
              {cfg.profiles.length > 1 && (
                <label className="field-row">
                  <span>{t("settings.promptPlusFor")}</span>
                  <select className="select" value={plusProfile.id} onChange={(e) => setPlusModel(e.target.value)}>
                    {cfg.profiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.displayName}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <EnhancerPrompt
                label={t("settings.enhancerT2i")}
                help={t("settings.enhancerT2iHelp")}
                value={plusOwn.t2i ?? ""}
                builtin={plusBuiltin?.t2i ?? null}
                max={enhancerDefaults?.max_chars ?? 20000}
                onChange={(v) => setPlus({ t2i: v })}
              />
              <EnhancerPrompt
                label={t("settings.enhancerEdit")}
                help={t("settings.enhancerEditHelp")}
                value={plusOwn.edit ?? ""}
                builtin={plusBuiltin?.edit ?? null}
                max={enhancerDefaults?.max_chars ?? 20000}
                onChange={(v) => setPlus({ edit: v })}
              />
              <EnhancerPrompt
                label={t("settings.enhancerCompose")}
                help={t("settings.enhancerComposeHelp")}
                value={plusOwn.compose ?? ""}
                builtin={plusBuiltin?.compose ?? null}
                max={enhancerDefaults?.max_chars ?? 20000}
                onChange={(v) => setPlus({ compose: v })}
              />
              </>
              )}
            </>
          )}

          {tab === "devices" && <RemoteAccess />}
          {tab === "users" && admin && <UsersSettings />}
          {tab === "account" && <AccountSettings />}

          {tab === "models" && (
            <>
              <PathField label={t("settings.sdcppFolder")} value={cfg.sdcppDir} folder onChange={(v) => set({ sdcppDir: v })} />
              {cfg.profiles.length > 1 ? (
                <label className="field-row">
                  <span>{t("settings.model")}</span>
                  <select className="select" value={profile.id} onChange={(e) => set({ activeProfile: e.target.value })}>
                    {cfg.profiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.displayName}
                      </option>
                    ))}
                  </select>
                </label>
              ) : (
                <span className="muted">{t("settings.modelNamed", { name: profile.displayName })}</span>
              )}
              {cfg.profiles.length > 1 && <span className="muted">{t("settings.modelDefaultHelp")}</span>}
              <HfModels
                profiles={cfg.profiles}
                onChanged={reloadProfiles}
                onLoras={(id) => {
                  setLoraFocus(id);
                  setTab("lora");
                }}
              />
              <div className="setting-card" id="settings-steps">
                <div className="setting-card-text">
                  <strong>{t("settings.steps")}</strong>
                  <span className="muted">{t("settings.stepsHelp")}</span>
                </div>
                {cfg.profiles.map((p) => (
                  <label className="field-row" key={p.id}>
                    <span>{p.displayName}</span>
                    <StepsField
                      value={p.steps ?? null}
                      own={modelSteps(p)}
                      onChange={(steps) => set({ profiles: cfg.profiles.map((q) => (q.id === p.id ? { ...q, steps } : q)) })}
                    />
                  </label>
                ))}
              </div>
              <UpscalerControls
                model={cfg.upscalerModel}
                blend={cfg.upscaleBlend}
                onModel={(m) => applyNow({ upscalerModel: m })}
                onBlend={(b) => setCfg({ ...cfg, upscaleBlend: b })}
                onBlendDone={() => applyNow({ upscaleBlend: cfg.upscaleBlend })}
              />
              {upscaler && !upscaler.ok && <span className="muted">{upscaler.detail}</span>}
              <div className="field-row">
                <span>{t("settings.upscalePrescale")}</span>
                <Switch on={cfg.upscalePrescale} onChange={(v) => applyNow({ upscalePrescale: v })} />
              </div>
              <span className="muted" style={{ marginTop: -10 }}>{t("settings.upscalePrescaleHint")}</span>
              {legacy && legacy.files.length > 0 && (
                <div className="setting-card">
                  <div className="setting-card-text">
                    <strong>{t("settings.legacyTitle")}</strong>
                    <span className="muted">{t("settings.legacyText", { files: legacy.files.map((f) => f.split(/[\\/]/).pop()).join(", ") })}</span>
                  </div>
                  <button className="btn" onClick={removeLegacy}>
                    <Trash2 size={15} /> {t("settings.deleteSize", { size: formatBytes(legacy.bytes) })}
                  </button>
                </div>
              )}
            </>
          )}

          {tab === "performance" && mac && (
            <>
              <div className="field">
                <span>{t("settings.engine")}</span>
                <span>{cfg.macEngine ? t("settings.macEngine") : t("settings.metalEngine")}</span>
              </div>
              <div className="field-row">
                <span>{t("settings.macEngine")}</span>
                <Switch on={!!cfg.macEngine} onChange={(v) => set({ macEngine: v })} />
              </div>
              <span className="muted" style={{ marginTop: -10 }}>{t("settings.macEngineHint")}</span>
              {!inBrowser && <MacBench blocked={dirty ? t("settings.saveOrDiscardFirst") : !cfg.macEngine ? t("settings.benchNeedsMacEngine") : null} />}
              {!cfg.macEngine && (
              <div className="field">
                <span>{t("settings.modelMemory")}</span>
                <Seg<TextEncoderPlacement>
                  value={cfg.textEncoderPlacement === "disk" ? "disk" : "gpu"}
                  options={[
                    { value: "gpu", label: t("settings.keepLoaded") },
                    { value: "disk", label: t("settings.loadWhenNeeded") },
                  ]}
                  onChange={(v) => set({ textEncoderPlacement: v })}
                />
                <span className="muted">{t("settings.modelMemoryHint")}</span>
              </div>
              )}
              <label className="field-row">
                <span>{t("settings.macReserve")}</span>
                <input className="input" type="number" min={0} max={16} step={0.5} style={{ width: 90 }} value={cfg.vramReserveGib} onChange={(e) => set({ vramReserveGib: Math.max(0, Number(e.target.value) || 0) })} />
              </label>
            </>
          )}

          {tab === "performance" && !mac && (
            <>
              <div className="field">
                <span>{t("settings.engine")}</span>
                <span>{cfg.gpuBackend === "vulkan" ? "Vulkan" : "CUDA (NVIDIA)"}</span>
                <span className="muted">{t("settings.switchEngineHint")}</span>
              </div>
              <label className="field-row">
                <span>{t("settings.gpuDevice")}</span>
                <select className="select" value={cfg.device} onChange={(e) => set({ device: e.target.value })}>
                  {(devices.length ? devices : [[cfg.device, ""] as [string, string]]).map(([n, d]) => (
                    <option key={n} value={n.toLowerCase()}>
                      {n}
                      {d ? ` — ${d}` : ""}
                    </option>
                  ))}
                </select>
              </label>
              <div className="field">
                <span>{t("settings.textEncoderWeights")}</span>
                <Seg<TextEncoderPlacement>
                  value={cfg.textEncoderPlacement}
                  options={[
                    { value: "ram", label: "RAM" },
                    { value: "gpu", label: "GPU" },
                    { value: "cpu", label: "CPU" },
                    { value: "auto", label: t("common.auto") },
                  ]}
                  onChange={(v) => set({ textEncoderPlacement: v })}
                />
                <span className="muted">{t("settings.textEncoderWeightsHint")}</span>
              </div>
              <label className="field-row">
                <span>{t("settings.vramReserve")}</span>
                <input className="input" type="number" min={0} max={16} step={0.5} style={{ width: 90 }} value={cfg.vramReserveGib} onChange={(e) => set({ vramReserveGib: Math.max(0, Number(e.target.value) || 0) })} />
              </label>
            </>
          )}

          {tab === "performance" && (
            <>
              <div className="field-row">
                <span>{t("settings.flashAttention")}</span>
                <Switch on={cfg.flashAttention} onChange={(v) => set({ flashAttention: v })} />
              </div>
              {cfg.gpuBackend === "cuda" && (
                <>
                  <div className="field-row">
                    <span>{t("settings.sageAttention")}</span>
                    <Switch on={cfg.sageAttention && !cfg.sageUnsupported} disabled={cfg.sageUnsupported} onChange={(v) => set({ sageAttention: v })} />
                  </div>
                  {cfg.sageUnsupported && <span className="muted" style={{ marginTop: -10 }}>{t("settings.sageUnsupported")}</span>}
                </>
              )}
              <label className="field-row">
                <span>{t("settings.vaeTileSize")}</span>
                <input className="input" type="number" min={0} max={2048} step={128} style={{ width: 90 }} value={cfg.vaeTileSize} onChange={(e) => set({ vaeTileSize: Math.max(0, Math.round(Number(e.target.value) || 0)) })} />
              </label>
              {cfg.gpuBackend === "vulkan" && <span className="muted" style={{ marginTop: -10 }}>{t("settings.vulkanTileHint")}</span>}
              <div className="field">
                <span>{t("settings.prefixCache")}</span>
                <Seg<string>
                  value={cfg.prefixCacheType}
                  options={[
                    { value: "q8_0", label: t("settings.prefixCache8bit") },
                    { value: "f16", label: "FP16" },
                    { value: "auto", label: t("common.auto") },
                    { value: "off", label: t("common.off") },
                  ]}
                  onChange={(v) => set({ prefixCacheType: v })}
                />
                <span className="muted">{cfg.gpuBackend === "cuda" ? t("settings.prefixCacheHintCuda") : t("settings.prefixCacheHint")}</span>
              </div>
              {cfg.textEncoderPlacement !== "disk" && (
                <div className="field-row">
                  <span>{t("settings.eagerLoad")}</span>
                  <Switch on={cfg.eagerLoad} onChange={(v) => set({ eagerLoad: v })} />
                </div>
              )}
              <label className="field-row">
                <span>{t("settings.upscaleTileSize")}</span>
                <input className="input" type="number" min={0} max={1024} step={64} style={{ width: 90 }} value={cfg.upscaleTileSize} onChange={(e) => set({ upscaleTileSize: Math.max(0, Math.round(Number(e.target.value) || 0)) })} />
              </label>
              <span className="muted" style={{ marginTop: -10 }}>{t("settings.upscaleTileSizeHint")}</span>
              {!mac && (
                <>
                  <label className="field-row">
                    <span>{t("settings.vramOverride")}</span>
                    <input className="input" type="number" min={0} max={196608} step={1024} style={{ width: 100 }} value={cfg.vramOverrideMib} onChange={(e) => set({ vramOverrideMib: Math.max(0, Math.round(Number(e.target.value) || 0)) })} />
                  </label>
                  <span className="muted" style={{ marginTop: -10 }}>{t("settings.vramOverrideHint")}</span>
                </>
              )}
              {!inBrowser && (
              <>
              <label className="field-row">
                <span>{t("settings.serverPort")}</span>
                <input className="input" type="number" min={1024} max={65535} style={{ width: 100 }} value={cfg.serverPort} onChange={(e) => set({ serverPort: Number(e.target.value) || cfg.serverPort })} />
              </label>
              <label className="field">
                <span>{t("settings.extraServerArgs")}</span>
                <input className="input" type="text" spellCheck={false} placeholder={t("settings.extraServerArgsPlaceholder")} value={cfg.extraServerArgs.join(" ")} onChange={(e) => set({ extraServerArgs: e.target.value.split(/\s+/).filter(Boolean) })} />
              </label>
              </>
              )}
              {!inBrowser && <span className="muted">{t("settings.serverLocalOnly")}</span>}
            </>
          )}

          {tab === "lora" && <LoraSettings focus={loraFocus} />}
          {tab === "skills" && <SkillSettings />}
          {tab === "diagnostics" && <Diagnostics />}
          {/* On a phone Save sits at the foot of the page (the tabs scroll sideways). */}
          {admin && (tab === "general" || tab === "models" || tab === "performance") && (
            <div className="modal-save">
              <button className="btn primary" disabled={!dirty} onClick={save}>
                {t("common.save")}
              </button>
            </div>
          )}
        </div>
        {leaving && (
          <div className="modal-ask" role="alertdialog" aria-label={t("settings.unsavedChanges")}>
            <div className="modal-ask-box">
              <strong>{t("settings.saveChangesQuestion")}</strong>
              <span className="muted">{t("settings.saveChangesText")}</span>
              <div className="modal-ask-actions">
                <button className="btn ghost" onClick={() => setLeaving(null)}>
                  {t("common.cancel")}
                </button>
                <button
                  className="btn"
                  onClick={() => {
                    const then = leaving;
                    setLeaving(null);
                    setDirty(false);
                    then();
                  }}
                >
                  {t("settings.discard")}
                </button>
                <button
                  className="btn primary"
                  autoFocus
                  onClick={async () => {
                    const then = leaving;
                    setLeaving(null);
                    if (await save()) then();
                  }}
                >
                  {t("common.save")}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
