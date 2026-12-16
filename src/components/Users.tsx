// Settings → Users (admins): the accounts of this Kokon, each with its own library; admins see
// every library and change settings (crates/qls-core/src/users.rs). Settings → Account (in a
// browser, everyone): who is signed in, their own password, signing out.

import { Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { api, currentUser, type UserAccount } from "../lib/api";
import { t } from "../lib/i18n";
import { native } from "../lib/native";
import { toastError, toastInfo } from "../lib/store";
import { IconButton } from "./ui";

const roleLabel = (r: UserAccount["role"]) => (r === "admin" ? t("users.roleAdmin") : t("users.roleUser"));

/** A new password for one account, typed in place. */
function PasswordRow({ user, min, onDone }: { user: UserAccount; min: number; onDone: () => void }) {
  const [password, setPassword] = useState("");
  const short = password.length > 0 && password.length < min;
  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!password || short) return;
    try {
      await api.updateUser(user.id, { password });
      toastInfo(t("users.passwordChanged", { name: user.name }));
      onDone();
    } catch (err) {
      toastError(err);
    }
  };
  return (
    <form className="path-row" onSubmit={save}>
      <input className="input" type="password" autoComplete="new-password" autoFocus placeholder={t("remote.minChars", { count: min })} value={password} onChange={(e) => setPassword(e.target.value)} />
      <button className="btn primary" type="submit" disabled={!password || short}>
        {t("remote.change")}
      </button>
      <button className="btn" type="button" onClick={onDone}>
        {t("common.cancel")}
      </button>
    </form>
  );
}

export function UsersSettings() {
  const [users, setUsers] = useState<UserAccount[] | null>(null);
  const [min, setMin] = useState(8);
  const [editing, setEditing] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<UserAccount["role"]>("user");
  const [busy, setBusy] = useState(false);
  const load = () =>
    api.users().then((r) => {
      setUsers(r.users);
      setMin(r.min_password_chars);
    }, toastError);
  useEffect(() => {
    load();
  }, []);
  if (!users) return null;
  const me = currentUser();
  const short = password.length > 0 && password.length < min;

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !password || short || busy) return;
    setBusy(true);
    try {
      const u = await api.addUser(name.trim(), password, role);
      toastInfo(t("users.added", { name: u.name }));
      setName("");
      setPassword("");
      setRole("user");
      load();
    } catch (err) {
      toastError(err);
    } finally {
      setBusy(false);
    }
  };
  const setUserRole = async (u: UserAccount, r: UserAccount["role"]) => {
    try {
      await api.updateUser(u.id, { role: r });
      load();
    } catch (err) {
      toastError(err);
    }
  };
  const remove = async (u: UserAccount) => {
    if (!(await native.confirm(t("users.removeConfirm", { name: u.name }), t("users.removeTitle")))) return;
    try {
      await api.removeUser(u.id);
      toastInfo(t("users.removed", { name: u.name }));
      load();
    } catch (err) {
      toastError(err);
    }
  };

  return (
    <>
      <span className="muted">{t("users.intro")}</span>
      <div className="users-list">
        {users.map((u) => (
          <div key={u.id} className="setting-card users-row">
            <div className="setting-card-text">
              <strong>
                {u.name}
                {me?.id === u.id && <span className="muted"> · {t("users.you")}</span>}
              </strong>
              {u.id === "admin" && <span className="muted">{t("users.adminAccountHint")}</span>}
              {editing === u.id && <PasswordRow user={u} min={min} onDone={() => setEditing(null)} />}
            </div>
            {u.id === "admin" ? (
              <span className="muted">{roleLabel(u.role)}</span>
            ) : (
              <select className="input" aria-label={t("users.role")} value={u.role} onChange={(e) => setUserRole(u, e.target.value as UserAccount["role"])}>
                <option value="user">{t("users.roleUser")}</option>
                <option value="admin">{t("users.roleAdmin")}</option>
              </select>
            )}
            {/* One's own password is changed under Account, with the current one (here it would sign them out). */}
            {editing !== u.id && me?.id !== u.id && (
              <button className="btn" onClick={() => setEditing(u.id)}>
                {t("users.setPassword")}
              </button>
            )}
            {u.id !== "admin" && (
              <IconButton title={t("users.remove")} onClick={() => remove(u)}>
                <Trash2 size={16} />
              </IconButton>
            )}
          </div>
        ))}
      </div>

      <form className="field" onSubmit={add}>
        <span>{t("users.addTitle")}</span>
        <div className="path-row">
          <input className="input" type="text" autoComplete="off" autoCapitalize="none" spellCheck={false} placeholder={t("login.name")} aria-label={t("login.name")} value={name} onChange={(e) => setName(e.target.value)} />
          <input className="input" type="password" autoComplete="new-password" placeholder={t("remote.minChars", { count: min })} aria-label={t("login.password")} value={password} onChange={(e) => setPassword(e.target.value)} />
          <select className="input" aria-label={t("users.role")} value={role} onChange={(e) => setRole(e.target.value as UserAccount["role"])} style={{ flex: "none", width: "auto" }}>
            <option value="user">{t("users.roleUser")}</option>
            <option value="admin">{t("users.roleAdmin")}</option>
          </select>
          <button className="btn primary" type="submit" disabled={!name.trim() || !password || short || busy}>
            {t("users.add")}
          </button>
        </div>
        <span className="muted">{short ? t("remote.minCharsSentence", { count: min }) : t("users.addHint")}</span>
      </form>
    </>
  );
}

export function AccountSettings() {
  const me = currentUser();
  const [current, setCurrent] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const min = 8;
  const short = password.length > 0 && password.length < min;
  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!current || !password || short || busy) return;
    setBusy(true);
    try {
      await api.changePassword(current, password);
      setCurrent("");
      setPassword("");
      toastInfo(t("users.ownPasswordChanged"));
    } catch (err) {
      toastError(err);
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      {me && (
        <div className="field-row">
          <span>{t("users.signedInAs", { name: me.name, role: roleLabel(me.role) })}</span>
          <button className="btn" onClick={() => api.logout().then(() => location.reload(), toastError)}>
            {t("settings.signOut")}
          </button>
        </div>
      )}
      {me?.role === "user" && <span className="muted">{t("users.userHint")}</span>}
      <form className="field" onSubmit={save}>
        <span>{t("remote.changePassword")}</span>
        <input className="input" type="password" autoComplete="current-password" placeholder={t("users.currentPassword")} aria-label={t("users.currentPassword")} value={current} onChange={(e) => setCurrent(e.target.value)} />
        <div className="path-row">
          <input className="input" type="password" autoComplete="new-password" placeholder={t("remote.minChars", { count: min })} aria-label={t("users.newPassword")} value={password} onChange={(e) => setPassword(e.target.value)} />
          <button className="btn primary" type="submit" disabled={!current || !password || short || busy}>
            {t("remote.change")}
          </button>
        </div>
        <span className="muted">{short ? t("remote.minCharsSentence", { count: min }) : t("users.ownPasswordHint")}</span>
      </form>
    </>
  );
}
