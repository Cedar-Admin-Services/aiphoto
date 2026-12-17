// The top bar: the project's title, then undo/redo, the update pill, the status capsule,
// private mode, the Help menu (shortcuts, video guides, prompt tips) and (only while the sidebar is hidden) Settings, then the window's
// buttons. Its own file so the launch video (marketing/video) shows the same bar.
import { ArrowDownToLine, CircleHelp, CirclePlay, EyeOff, Hourglass, Keyboard, Lightbulb, LogOut, PanelLeft, Redo2, Settings, SquarePen, Undo2, X } from "lucide-react";
import { activeQueue, formatDuration, jobLabel, queueAhead } from "../lib/logic";
import type { ReactNode } from "react";
import { api, isAdmin } from "../lib/api";
import { native } from "../lib/native";
import { haptic } from "../lib/haptics";
import { inBrowser, isNarrow, shortcut } from "../lib/platform";
import { getState, isMissingModel, myId, newProject, openModelSetup, redoVersion, refreshStatus, setPrivateMode, setState, signOut, toastError, undoKey, undoVersion, useStore } from "../lib/store";
import { installUpdate } from "../lib/updates";
import { SilkSpin } from "./Cocoon";
import { ProjectTitle, Wordmark } from "./Sidebar";
import { WindowControls } from "./TitleBar";
import { VIDEOS } from "../lib/videos";
import { IconButton, Popover } from "./ui";
import { t } from "../lib/i18n";

/** `quiet`: nothing while the model is loaded and idle (the phone bar has no room for "all is well"). */
export function StatusIndicator({ quiet = false }: { quiet?: boolean }) {
  const connected = useStore((s) => s.connected);
  const server = useStore((s) => s.server);
  const busy = useStore((s) => Object.values(s.jobs).some((j) => !["done", "failed", "cancelled"].includes(j.status)));
  let cls = "dot";
  let text = t("topBar.connecting");
  let title = "";
  if (connected) {
    switch (server.state) {
      case "ready":
        cls = "dot ready";
        text = busy ? t("topBar.working") : t("topBar.ready");
        title = server.owned ? t("topBar.modelLoaded") : t("topBar.externalServer");
        break;
      case "starting":
        cls = "dot busy";
        text = t("topBar.loadingModel");
        break;
      case "error":
        cls = "dot error";
        text = server.error?.message ?? t("topBar.serverError");
        title = isMissingModel(server.error) ? t("topBar.findMissingFile") : t("topBar.openDiagnostics");
        break;
      default:
        text = t("topBar.modelNotLoaded");
        title = t("topBar.clickToLoad");
    }
  }
  if (quiet && cls === "dot ready" && !busy) return null;
  return (
    <button
      className="status"
      title={title}
      onClick={() => {
        if (server.state === "error" && isMissingModel(server.error)) openModelSetup(server.error);
        else if (server.state === "error") setState({ overlay: "settings" });
        else if (server.state === "stopped" && connected) api.startBackend().then(refreshStatus, toastError);
      }}
    >
      {cls === "dot busy" || (cls === "dot ready" && busy) ? <SilkSpin size={18} /> : <span className={cls} />}
      <span style={{ maxWidth: 360, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{text}</span>
    </button>
  );
}

/** Undo / Redo between versions: back to the image the current one was made from. */
function HistoryButtons() {
  const canUndo = useStore((s) => undoKey(s) !== null);
  const canRedo = useStore((s) => s.redo.length > 0);
  if (!canUndo && !canRedo) return null;
  return (
    <>
      <IconButton title={t("topBar.undo", { shortcut: shortcut("Z") })} onClick={undoVersion} disabled={!canUndo}>
        <Undo2 size={18} />
      </IconButton>
      <IconButton title={t("topBar.redo", { shortcut: shortcut("Y") })} onClick={redoVersion} disabled={!canRedo}>
        <Redo2 size={18} />
      </IconButton>
    </>
  );
}

/** "Update" pill in the top bar once a newer release is found; one click installs it. */
function UpdatePill() {
  const update = useStore((s) => s.update);
  if (!update) return null;
  const busy = update.phase !== "available";
  const click = async () => {
    const running = Object.values(getState().jobs).some((j) => !["done", "failed", "cancelled"].includes(j.status));
    const msg = running ? t("topBar.installConfirmRunning", { version: update.version }) : t("topBar.installConfirm", { version: update.version });
    if (await native.confirm(update.notes ? t("topBar.installConfirmNotes", { message: msg, notes: update.notes }) : msg, t("topBar.updateKokon"))) installUpdate();
  };
  const label =
    update.phase === "downloading"
      ? update.progress != null
        ? t("topBar.downloadingPercent", { percent: Math.round(update.progress * 100) })
        : t("topBar.downloading")
      : update.phase === "installing"
        ? t("topBar.installing")
        : t("topBar.updateTo", { version: update.version });
  return (
    <button className="update-pill" onClick={click} disabled={busy} title={t("topBar.updateAvailable", { version: update.version })}>
      <ArrowDownToLine size={14} /> {label}
    </button>
  );
}

function PrivateToggle() {
  const on = useStore((s) => s.privateMode);
  return on ? (
    <button className="private-pill" onClick={togglePrivateMode} title={t("topBar.privateOnTooltip")}>
      <EyeOff size={15} /> {t("topBar.private")}
    </button>
  ) : (
    <IconButton title={t("topBar.privateOffTooltip")} onClick={togglePrivateMode}>
      <EyeOff size={18} />
    </IconButton>
  );
}

/** Private mode from the phone's library: turning it off asks first (its images are deleted). */
export function togglePrivateMode() {
  if (isNarrow()) haptic();
  setPrivateMode(!getState().privateMode, () => native.confirm(t("topBar.privateOffConfirm"), t("topBar.privateMode")));
}

/** The "?" button: shortcuts, the video guides on YouTube (opened in the browser) and the prompt tips. */
export function HelpMenu() {
  const item = (icon: ReactNode, label: string, onClick: () => void, sub?: string) => (
    <button className="opt" role="menuitem" onClick={onClick}>
      <span className="check">{icon}</span>
      <span>{label}</span>
      {sub && <span className="sub">{sub}</span>}
    </button>
  );
  const video = (v: { url: string; title: string }, close: () => void) =>
    item(<CirclePlay size={15} />, v.title, () => (close(), native.openLink(v.url).catch(toastError)));
  return (
    <Popover
      className="help-menu"
      placement="bottom-end"
      trigger={(open, toggle) => (
        <button className={`icon-btn ${open ? "active" : ""}`} title={t("topBar.help")} aria-label={t("topBar.help")} aria-haspopup="menu" aria-expanded={open} onClick={toggle}>
          <CircleHelp size={18} />
        </button>
      )}
    >
      {(close) => (
        <div role="menu" aria-label={t("topBar.help")}>
          {item(<Keyboard size={15} />, t("topBar.keyboardShortcuts"), () => (close(), setState({ overlay: "shortcuts" })), "?")}
          {item(<Lightbulb size={15} />, t("topBar.promptTips"), () => (close(), setState({ overlay: "prompt-tips" })))}
          <div className="menu-sep" />
          <div className="label">{t("topBar.videoGuides")}</div>
          {video(VIDEOS.useCases, close)}
          {video(VIDEOS.update012, close)}
          {video(VIDEOS.remote011, close)}
        </div>
      )}
    </Popover>
  );
}

/** Admins (with other accounts): every job being made or waiting, whose it is, and a way to
 * cancel one. */
function AdminQueue() {
  const jobs = useStore((s) => s.jobs);
  const accounts = useStore((s) => s.accounts);
  const queue = activeQueue(Object.values(jobs));
  if (!queue.length) return null;
  const { count, seconds } = queueAhead(queue, Date.now());
  const label = t("topBar.queue", { count, time: formatDuration(seconds) });
  const whose = (owner?: string | null) => ((owner ?? "admin") === myId() ? t("queue.you") : (accounts[owner ?? "admin"] ?? owner ?? "admin"));
  const cancel = (id: string, owner?: string | null) => {
    if ((owner ?? "admin") !== myId() && !window.confirm(t("queue.cancelConfirm", { name: whose(owner) }))) return;
    api.cancel(id).catch(toastError);
  };
  return (
    <Popover
      className="queue-menu"
      placement="bottom-end"
      trigger={(open, toggle) => (
        <button className={`queue-chip clickable ${open ? "active" : ""}`} title={t("queue.title")} aria-label={label} aria-haspopup="dialog" aria-expanded={open} onClick={toggle}>
          <Hourglass size={14} /> {label}
        </button>
      )}
    >
      {() => (
        <div role="dialog" aria-label={t("queue.title")}>
          <div className="label">{t("queue.title")}</div>
          <ul className="queue-list">
            {queue.map((j) => (
              <li key={j.id}>
                <div className="queue-row">
                  <strong>{whose(j.owner)}</strong>
                  <span className="muted">{jobLabel(j)}</span>
                </div>
                <span className="queue-prompt" title={j.prompt}>
                  {j.prompt.trim() || t("queue.noPrompt")}
                </span>
                <IconButton title={t("queue.cancel")} onClick={() => cancel(j.id, j.owner)}>
                  <X size={15} />
                </IconButton>
              </li>
            ))}
          </ul>
        </div>
      )}
    </Popover>
  );
}

/** The shared queue, while other accounts' work is in it: how many jobs and about how long, so a
 * person knows what theirs waits for. Hidden when only one's own jobs run (their cards show it). */
function QueueChip() {
  const jobs = useStore((s) => s.jobs);
  const manyAccounts = useStore((s) => Object.keys(s.accounts).length > 1);
  if (isAdmin() && manyAccounts) return <AdminQueue />;
  const list = Object.values(jobs);
  if (!list.some((j) => j.redacted && !["done", "failed", "cancelled"].includes(j.status))) return null;
  const { count, seconds } = queueAhead(list, Date.now());
  if (!count) return null;
  const label = t("topBar.queue", { count, time: formatDuration(seconds) });
  return (
    <span className="queue-chip" title={t("topBar.queueTooltip")} aria-label={label}>
      <Hourglass size={14} /> {label}
    </span>
  );
}

export function TopBar() {
  const overlay = useStore((s) => s.overlay);
  const needsSetup = useStore((s) => s.needsSetup);
  const sidebar = useStore((s) => s.sidebar);
  return (
    <div className="topbar" data-tauri-drag-region>
      <div className="brand" data-tauri-drag-region>
        {(!sidebar || needsSetup) && <Wordmark />}
        {!sidebar && !needsSetup && (
          <>
            <IconButton title={t("topBar.showSidebar")} onClick={() => setState({ sidebar: true })}>
              <PanelLeft size={18} />
            </IconButton>
            <IconButton title={t("topBar.newImage")} onClick={newProject}>
              <SquarePen size={18} />
            </IconButton>
          </>
        )}
        {overlay === "gallery" ? <span className="project-title">{t("topBar.allImages")}</span> : !needsSetup && <ProjectTitle />}
      </div>
      <div className="toolbar" data-tauri-drag-region>
        {!needsSetup && <HistoryButtons />}
        <UpdatePill />
        <QueueChip />
        <StatusIndicator />
        {!needsSetup && <PrivateToggle />}
        <HelpMenu />
        {/* Settings lives at the foot of the sidebar; here only while the sidebar is hidden. */}
        {(!sidebar || needsSetup) && inBrowser && (
          <IconButton title={t("settings.signOut")} onClick={signOut}>
            <LogOut size={18} />
          </IconButton>
        )}
        {(!sidebar || needsSetup) && (
          <IconButton title={t("topBar.settings")} onClick={() => setState({ overlay: "settings" })}>
            <Settings size={18} />
          </IconButton>
        )}
      </div>
      <WindowControls />
    </div>
  );
}
