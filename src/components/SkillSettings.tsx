import { BookOpen, Paperclip, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { toastError, toastInfo } from "../lib/store";
import type { SkillFamily } from "../lib/types";

/** Settings → Skills: a Prompt+ guide per model family (a SKILL.md or a .skill package). */
export function SkillSettings() {
  const [families, setFamilies] = useState<SkillFamily[]>([]);
  const [busy, setBusy] = useState<string>();
  const file = useRef<HTMLInputElement>(null);
  const target = useRef<string>("");
  const load = () => api.skills().then((r) => setFamilies(r.families), toastError);
  useEffect(() => {
    load();
  }, []);
  const pick = (family: string) => {
    target.current = family;
    file.current?.click();
  };
  const sent = async (f: File | undefined) => {
    if (file.current) file.current.value = "";
    if (!f) return;
    setBusy(target.current);
    try {
      const { skill } = await api.attachSkill(target.current, f);
      toastInfo(t("skills.attached", { name: skill.name }));
    } catch (e) {
      toastError(e);
    } finally {
      setBusy(undefined);
      load();
    }
  };
  const remove = async (family: string) => {
    try {
      await api.removeSkill(family);
    } catch (e) {
      toastError(e);
    }
    load();
  };
  return (
    <>
      <div className="setting-card">
        <div className="setting-card-text">
          <strong>{t("skills.title")}</strong>
          <span className="muted">{t("skills.intro")}</span>
        </div>
      </div>
      <input ref={file} type="file" accept=".md,.txt,.skill,.zip" hidden onChange={(e) => sent(e.target.files?.[0])} />
      {families.map((f) => (
        <div className="setting-card lora-model" key={f.family}>
          <div className="setting-card-text">
            <strong>{f.label}</strong>
            {!f.installed && <span className="muted">{t("skills.notInstalled")}</span>}
          </div>
          {f.skill ? (
            <div className="lora-add">
              <span>
                <BookOpen size={15} /> {f.skill.name} <span className="muted">{t("skills.size", { chars: f.skill.chars.toLocaleString() })}</span>
              </span>
              <button className="btn" disabled={!!busy} onClick={() => pick(f.family)}>
                <Paperclip size={15} /> {t("skills.replace")}
              </button>
              <button className="btn" aria-label={t("skills.remove")} title={t("skills.remove")} onClick={() => remove(f.family)}>
                <Trash2 size={15} />
              </button>
            </div>
          ) : (
            <div className="lora-add">
              <span className="muted">{t("skills.none")}</span>
              <button className="btn" disabled={!!busy} onClick={() => pick(f.family)}>
                <Paperclip size={15} /> {busy === f.family ? t("skills.reading") : t("skills.attach")}
              </button>
            </div>
          )}
        </div>
      ))}
    </>
  );
}
