// Sign-in for Kokon opened in a browser on another device: an account's name and password (Settings
// → Users), or no name for the admin account, whose password is set in the desktop app (Settings →
// Other devices) or with `kokon-service --set-password`. Once per browser; the session lasts 90 days
// or until the password changes.

import { useEffect, useRef, useState } from "react";
import { ApiError, api } from "../lib/api";
import { KokonMark } from "./Welcome";
import { t } from "../lib/i18n";

export function Login({ onSignedIn }: { onSignedIn: () => void }) {
  const [name, setName] = useState(() => localStorage.getItem("kokon.lastUser") ?? "");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [noPassword, setNoPassword] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const nameInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.session().then((s) => setNoPassword(!s.password_set), () => {});
    (name ? input : nameInput).current?.focus();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!password || busy) return;
    setBusy(true);
    setError(null);
    try {
      await api.login(name, password);
      localStorage.setItem("kokon.lastUser", name.trim());
      onSignedIn();
    } catch (err) {
      setError(err instanceof ApiError ? err.body.message : t("login.notReachable"));
      setPassword("");
      input.current?.focus();
    } finally {
      setBusy(false);
    }
  };

  return (
    <form className="login" onSubmit={submit}>
      <KokonMark size={48} />
      <strong>{t("login.title")}</strong>
      {noPassword ? (
        <span className="muted">{t("login.noPassword")}</span>
      ) : (
        <>
          <span className="muted">{t("login.enterPassword")}</span>
          <input
            ref={nameInput}
            className="input"
            type="text"
            autoComplete="username"
            autoCapitalize="none"
            spellCheck={false}
            placeholder={t("login.name")}
            aria-label={t("login.name")}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <input
            ref={input}
            className="input"
            type="password"
            autoComplete="current-password"
            placeholder={t("login.password")}
            aria-label={t("login.password")}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
          {error && (
            <span className="login-error" role="alert">
              {error}
            </span>
          )}
          <button className="btn primary" type="submit" disabled={!password || busy}>
            {busy ? t("login.signingIn") : t("login.signIn")}
          </button>
        </>
      )}
    </form>
  );
}
