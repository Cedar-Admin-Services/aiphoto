//! People who use this Kokon from a browser, each with their own library (gallery, uploads,
//! projects), and who may change what.
//!
//! - **admin** is the account that always exists: its password is the one Kokon had before
//!   accounts (`remote-auth.json`, set in Settings on this computer or with `--set-password`),
//!   and everything made before accounts is its. The desktop app, the MCP server and scripts with
//!   the token act as admin.
//! - Other accounts live in `users.json` (names and Argon2id hashes, never a password), with a
//!   role: an **admin** sees every library and changes settings; a **user** sees their own
//!   library and the queue (others' jobs without their content), and changes no setting.
//! - Something with no owner recorded (made before accounts) is admin's ([`owner_or_admin`]).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::error::{AppError, AppResult, ErrorCode};
use crate::remote;

/// The account that always exists (see the module notes).
pub const ADMIN_ID: &str = "admin";
pub const MAX_NAME_CHARS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Admin,
    User,
}

/// An account as the API shows it: never its password hash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserView {
    pub id: String,
    pub name: String,
    pub role: Role,
    #[serde(default)]
    pub created_at: String,
}

impl UserView {
    pub fn is_admin(&self) -> bool {
        self.role == Role::Admin
    }

    /// The account the desktop app, MCP and scripts act as.
    pub fn admin() -> Self {
        Self { id: ADMIN_ID.into(), name: ADMIN_ID.into(), role: Role::Admin, created_at: String::new() }
    }

    /// Whether this account may see (and use) what `owner` made.
    pub fn can_see(&self, owner: Option<&str>) -> bool {
        self.is_admin() || owner_or_admin(owner) == self.id
    }
}

/// The owner of something: admin's when none was recorded (made before accounts).
pub fn owner_or_admin(owner: Option<&str>) -> &str {
    owner.filter(|o| !o.is_empty()).unwrap_or(ADMIN_ID)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct User {
    id: String,
    name: String,
    role: Role,
    password_hash: String,
    #[serde(default)]
    created_at: String,
}

impl User {
    fn view(&self) -> UserView {
        UserView { id: self.id.clone(), name: self.name.clone(), role: self.role, created_at: self.created_at.clone() }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct UsersFile {
    users: Vec<User>,
}

/// `<data dir>/users.json`.
pub fn users_file(data_dir: &Path) -> PathBuf {
    data_dir.join("users.json")
}

/// The accounts other than admin. Admin's password stays in `remote-auth.json` (see
/// [`remote::set_password`]).
pub struct Users {
    /// `None`: in memory only (tests).
    file: Option<PathBuf>,
    list: Mutex<Vec<User>>,
}

impl Users {
    /// Loads `users.json`; a missing or unreadable file means no other accounts.
    pub fn open(data_dir: &Path) -> Self {
        let file = users_file(data_dir);
        let list = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str::<UsersFile>(&t).ok()).map(|f| f.users).unwrap_or_default();
        Self { file: Some(file), list: Mutex::new(list) }
    }

    pub fn in_memory() -> Self {
        Self { file: None, list: Mutex::new(Vec::new()) }
    }

    fn save(&self, list: &[User]) -> AppResult<()> {
        let Some(file) = &self.file else { return Ok(()) };
        let body = serde_json::to_string_pretty(&UsersFile { users: list.to_vec() }).map_err(AppError::internal)?;
        let tmp = file.with_extension("json.tmp");
        std::fs::write(&tmp, body).map_err(|e| AppError::io("save the accounts", &tmp, e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, file).map_err(|e| AppError::io("save the accounts", file, e))
    }

    /// Every account, admin first, then by name.
    pub fn list(&self) -> Vec<UserView> {
        let mut v: Vec<UserView> = self.list.lock().unwrap().iter().map(User::view).collect();
        v.sort_by_key(|u| u.name.to_lowercase());
        v.insert(0, UserView::admin());
        v
    }

    /// The account `id` (admin included), if it exists.
    pub fn get(&self, id: &str) -> Option<UserView> {
        if id == ADMIN_ID {
            return Some(UserView::admin());
        }
        self.list.lock().unwrap().iter().find(|u| u.id == id).map(User::view)
    }

    /// The account named `name` (any case) and its password hash; admin's hash is not here.
    pub fn find(&self, name: &str) -> Option<(UserView, String)> {
        let name = name.trim().to_lowercase();
        self.list.lock().unwrap().iter().find(|u| u.name.to_lowercase() == name).map(|u| (u.view(), u.password_hash.clone()))
    }

    /// A new account. Names: 1 to 32 letters, digits, `.`, `_` or `-`, unique whatever the case;
    /// "admin" is taken.
    pub fn create(&self, name: &str, password: &str, role: Role, now: &str) -> AppResult<UserView> {
        let name = check_name(name)?;
        let hash = remote::hash_password(password)?;
        let mut list = self.list.lock().unwrap();
        if name.eq_ignore_ascii_case(ADMIN_ID) || list.iter().any(|u| u.name.eq_ignore_ascii_case(&name)) {
            return Err(AppError::invalid(format!("There is already an account named {name}.")));
        }
        let user = User { id: format!("u_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]), name, role, password_hash: hash, created_at: now.into() };
        list.push(user.clone());
        if let Err(e) = self.save(&list) {
            list.pop();
            return Err(e);
        }
        Ok(user.view())
    }

    fn change(&self, id: &str, f: impl FnOnce(&mut User)) -> AppResult<UserView> {
        let mut list = self.list.lock().unwrap();
        let Some(i) = list.iter().position(|u| u.id == id) else {
            return Err(AppError::new(ErrorCode::NotFound, "Unknown account."));
        };
        let before = list[i].clone();
        f(&mut list[i]);
        let view = list[i].view();
        if let Err(e) = self.save(&list) {
            list[i] = before;
            return Err(e);
        }
        Ok(view)
    }

    /// A new password for account `id` (not admin: see [`remote::set_password`]).
    pub fn set_password(&self, id: &str, password: &str) -> AppResult<UserView> {
        let hash = remote::hash_password(password)?;
        self.change(id, |u| u.password_hash = hash)
    }

    /// Admin's own role cannot change: one admin always remains.
    pub fn set_role(&self, id: &str, role: Role) -> AppResult<UserView> {
        if id == ADMIN_ID {
            return Err(AppError::invalid("The admin account always stays an admin."));
        }
        self.change(id, |u| u.role = role)
    }

    /// Removes account `id`. What it made stays in the folder and in the gallery, seen by admins.
    pub fn delete(&self, id: &str) -> AppResult<()> {
        if id == ADMIN_ID {
            return Err(AppError::invalid("The admin account cannot be removed."));
        }
        let mut list = self.list.lock().unwrap();
        let Some(i) = list.iter().position(|u| u.id == id) else {
            return Err(AppError::new(ErrorCode::NotFound, "Unknown account."));
        };
        let gone = list.remove(i);
        if let Err(e) = self.save(&list) {
            list.insert(i, gone);
            return Err(e);
        }
        Ok(())
    }
}

/// A trimmed, valid account name.
pub fn check_name(name: &str) -> AppResult<String> {
    let name = name.trim();
    let ok = !name.is_empty()
        && name.chars().count() <= MAX_NAME_CHARS
        && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if !ok {
        return Err(AppError::invalid(format!("Use 1 to {MAX_NAME_CHARS} letters, digits, dots, dashes or underscores for the name.")));
    }
    Ok(name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accounts_are_kept_with_a_hash_only_and_admin_is_always_there() {
        let dir = tempfile::tempdir().unwrap();
        let u = Users::open(dir.path());
        assert_eq!(u.list(), vec![UserView::admin()]);
        let ana = u.create(" ana ", "correct horse", Role::User, "t").unwrap();
        assert_eq!(ana.name, "ana");
        assert!(ana.id.starts_with("u_"));
        let text = std::fs::read_to_string(users_file(dir.path())).unwrap();
        assert!(!text.contains("correct horse") && text.contains("$argon2id$"));
        let (found, hash) = Users::open(dir.path()).find("ANA").unwrap();
        assert_eq!(found, ana);
        assert!(remote::verify(&hash, "correct horse"));
        assert_eq!(u.list().iter().map(|v| v.name.as_str()).collect::<Vec<_>>(), ["admin", "ana"]);
        assert!(u.get(ADMIN_ID).unwrap().is_admin());
        assert!(u.find("admin").is_none(), "admin's password is not in users.json");
    }

    #[test]
    fn names_are_checked_and_unique() {
        let u = Users::in_memory();
        u.create("bob", "12345678", Role::User, "t").unwrap();
        for bad in ["", "   ", "a b", "x/y", &"n".repeat(33)] {
            assert_eq!(u.create(bad, "12345678", Role::User, "t").unwrap_err().code, ErrorCode::InvalidInput, "{bad:?}");
        }
        assert!(u.create("BOB", "12345678", Role::User, "t").is_err(), "names are unique whatever the case");
        assert!(u.create("Admin", "12345678", Role::User, "t").is_err(), "admin is taken");
        assert!(u.create("short", "1234567", Role::User, "t").is_err(), "8 characters at least");
        assert!(u.create("élodie_2.b-c", "12345678", Role::User, "t").is_ok());
    }

    #[test]
    fn roles_passwords_and_removal() {
        let u = Users::in_memory();
        let c = u.create("carla", "first pass", Role::User, "t").unwrap();
        assert!(!c.is_admin());
        assert!(u.set_role(&c.id, Role::Admin).unwrap().is_admin());
        assert!(u.set_role(ADMIN_ID, Role::User).is_err());
        u.set_password(&c.id, "second pass").unwrap();
        assert!(remote::verify(&u.find("carla").unwrap().1, "second pass"));
        assert!(u.set_password(&c.id, "short").is_err());
        assert!(u.delete(ADMIN_ID).is_err());
        u.delete(&c.id).unwrap();
        assert!(u.get(&c.id).is_none());
        assert_eq!(u.delete(&c.id).unwrap_err().code, ErrorCode::NotFound);
    }

    #[test]
    fn who_sees_what() {
        let admin = UserView::admin();
        let ana = UserView { id: "u_ana".into(), name: "ana".into(), role: Role::User, created_at: String::new() };
        let boss = UserView { role: Role::Admin, ..ana.clone() };
        assert!(ana.can_see(Some("u_ana")));
        assert!(!ana.can_see(Some("u_bob")));
        assert!(!ana.can_see(None), "what was made before accounts is admin's");
        assert!(admin.can_see(None) && admin.can_see(Some("u_bob")));
        assert!(boss.can_see(Some("u_bob")), "every admin sees everything");
        assert_eq!(owner_or_admin(Some("")), ADMIN_ID);
    }
}
