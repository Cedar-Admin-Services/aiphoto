// The client as a browser uses it (vitest runs without the Tauri shell, like a browser on
// another device): no token anywhere, the CSRF header on every change, and a sign-in again
// when the session ends.

import { afterEach, describe, expect, it, vi } from "vitest";
import { api, configure, isAdmin, myModel, setMe, setMyModel, setSignedOutHandler, subscribe, urls } from "./api";
import type { AppConfig } from "./types";
import { inBrowser } from "./platform";

function reply(status: number, body: unknown) {
  return Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
}

afterEach(() => vi.unstubAllGlobals());

describe("api in a browser", () => {
  it("runs as a browser in tests", () => expect(inBrowser).toBe(true));

  it("loads images and events without a token", () => {
    configure("/api/v1", "");
    expect(urls.gen("abc")).toBe("/api/v1/gallery/abc/image");
    expect(urls.inputThumb("x")).toBe("/api/v1/inputs/x/thumb");
    expect(urls.sourcePreview("gen:abc")).toBe("/api/v1/gallery/abc/preview");
    expect(urls.sourcePreview("input:x")).toBe("/api/v1/inputs/x/preview");
    expect(urls.lutPreview("warm", "gen:1", 512)).toBe("/api/v1/luts/warm/preview?source=gen%3A1&max=512");
  });

  it("sends the CSRF header on changes only, never a bearer token", async () => {
    configure("/api/v1", "");
    const fetch = vi.fn(() => reply(200, { ok: true }));
    vi.stubGlobal("fetch", fetch);
    await api.status();
    await api.setFavorite("g1", true);
    const [get, patch] = fetch.mock.calls as unknown as [string, RequestInit][];
    expect(get[0]).toBe("/api/v1/status");
    expect(get[1].headers).not.toHaveProperty("Authorization");
    expect(get[1].headers).not.toHaveProperty("x-kokon-csrf");
    expect(patch[1].headers).toMatchObject({ "x-kokon-csrf": "1", "Content-Type": "application/json" });
    expect(patch[1].headers).not.toHaveProperty("Authorization");
  });

  it("asks to sign in again when the session ends, but not for a wrong password", async () => {
    configure("/api/v1", "");
    const signedOut = vi.fn();
    setSignedOutHandler(signedOut);
    const ended = { error: { code: "login_required", message: "Sign in with the password." } };
    vi.stubGlobal("fetch", vi.fn(() => reply(401, ended)));
    await expect(api.gallery({})).rejects.toThrow("Sign in");
    expect(signedOut).toHaveBeenCalledTimes(1);
    await expect(api.login("", "wrong one")).rejects.toThrow();
    expect(signedOut).toHaveBeenCalledTimes(1);
  });

  it("goes to the sign-in as soon as the event stream fails for a signed-out browser", async () => {
    configure("/api/v1", "");
    const signedOut = vi.fn();
    setSignedOutHandler(signedOut);
    const streams: { onerror: (() => void) | null; close: () => void }[] = [];
    vi.stubGlobal("EventSource", class {
      onopen = null;
      onmessage = null;
      onerror: (() => void) | null = null;
      constructor(public url: string) {
        streams.push(this);
      }
      close() {}
    });
    let signedIn = true;
    vi.stubGlobal("fetch", vi.fn(() => reply(200, { signed_in: signedIn, password_set: true })));
    const stop = subscribe(() => {});
    // Still signed in (the service restarted): only the usual retry.
    streams[0].onerror?.();
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledTimes(1));
    expect(signedOut).not.toHaveBeenCalled();
    signedIn = false;
    streams[0].onerror?.();
    await vi.waitFor(() => expect(signedOut).toHaveBeenCalledTimes(1));
    expect((fetch as unknown as { mock: { calls: [string][] } }).mock.calls[1][0]).toBe("/api/v1/auth/session");
    stop();
  });

  it("keeps a user's own flags in this browser and refuses their settings changes", async () => {
    configure("/api/v1", "");
    setMe({ id: "u_ana", name: "ana", role: "user" });
    expect(isAdmin()).toBe(false);
    const stored = { outputDir: "/out", ui: { welcomeSeen: false } } as unknown as AppConfig;
    const fetch = vi.fn(() => reply(200, stored));
    vi.stubGlobal("fetch", fetch);
    const cfg = await api.config();
    await api.saveConfig({ ...cfg, ui: { ...(cfg.ui as object), welcomeSeen: true } });
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(((await api.config()).ui as Record<string, unknown>).welcomeSeen).toBe(true);
    await expect(api.saveConfig({ ...cfg, outputDir: "/elsewhere" })).rejects.toThrow();
    expect(fetch.mock.calls.every((c) => ((c as unknown[])[1] as RequestInit | undefined)?.method !== "PUT")).toBe(true);
    setMe({ id: "admin", name: "admin", role: "admin" });
    expect(isAdmin()).toBe(true);
    setMe(null);
    localStorage.clear();
  });

  it("sends the model each account chose with its jobs", async () => {
    configure("/api/v1", "");
    const fetch = vi.fn(() => reply(200, {}));
    vi.stubGlobal("fetch", fetch);
    const sent = () => JSON.parse(((fetch.mock.calls.at(-1) as unknown[])[1] as RequestInit).body as string);
    setMe({ id: "u_ana", name: "ana", role: "user" });
    await api.submit({ prompt: "a cat", mode: "auto", images: [] } as never);
    expect(sent().model).toBeUndefined();
    setMyModel("hf-mine");
    await api.submit({ prompt: "a cat", mode: "auto", images: [] } as never);
    expect(sent().model).toBe("hf-mine");
    await api.plan({ prompt: "a cat", mode: "auto", images: [] } as never);
    expect(sent().model).toBe("hf-mine");
    // The LoRAs offered follow it too, before a model is chosen in this session.
    const { currentModel } = await import("./store");
    const st = { model: "", status: { profile: { id: "hf-shared" } } } as never;
    expect(currentModel(st)).toBe("hf-mine");
    // Another account in this browser has its own choice.
    setMe({ id: "u_bo", name: "bo", role: "user" });
    expect(myModel()).toBe("");
    setMe({ id: "u_ana", name: "ana", role: "user" });
    setMyModel("");
    expect(myModel()).toBe("");
    setMe(null);
    localStorage.clear();
  });
});
