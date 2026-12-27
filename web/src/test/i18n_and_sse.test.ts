import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, uuid } from "../api/client";
import { subscribe, useStudioStore } from "../api/sse";
import type {
  AssetDTO, EventMap, JobPublicDTO, ProjectDTO, ProviderStatusDTO,
  SnapshotPayload, WireLocaleCatalog
} from "../api/types";
import zh from "../i18n/zh-CN";
import en from "../i18n/en-US";
import { formatStage, formatStepDetail, formatError } from "../i18n";

const parameterGroups = [
  ["PLANNING REEL_PLAN_READY", "duration_sec total_reels"],
  ["SUBMITTING_VIDEO POLLING_VIDEO DOWNLOADING_VIDEO EXTENDING_VIDEO GENERATING_IMAGES IMAGE_GENERATING IMAGE_READY VIDEO_SUBMITTING VIDEO_POLLING VIDEO_DOWNLOADING VIDEO_EXTENDING CLIP_VERIFIED CLOUD_CHECKPOINT_REUSED LOCAL_CLIP_REUSED", "reel total_reels"],
  ["WAIT_FOR_CAPACITY CAPACITY_WAIT", "retry_after_sec"],
  ["GENERATING_NARRATION NARRATION_GENERATING", "step total_steps"],
  ["UPLOADING_SOURCE ANALYZING_SCREEN SCANNING_PRIVACY APPLYING_PRIVACY RENDERING SCREEN_ANALYZING PRIVACY_SCANNING", "progress"],
  ["AWAITING_REVIEW REVIEW_REQUIRED", "privacy_count step_count"],
  ["CUTS_APPLIED MASKS_APPLIED", "count"],
  ["FAILED", "error_code reel"],
];

describe("VFS-STUDIO-1.0 localization", () => {
  for (const key of Object.keys(zh) as Array<keyof WireLocaleCatalog>) {
    it("matches both dictionaries and the exact parameters for " + key, () => {
      expect(Object.keys(zh[key]).sort()).toEqual(Object.keys(en[key]).sort());
      for (const catalog of [zh, en]) {
        for (const [code, value] of Object.entries(catalog[key])) {
          const params = ["stage", "step"].includes(key)
            ? parameterGroups.find(([codes]) => codes.split(" ").includes(code))?.[1] : "";
          expect(value.trim()).toBeTruthy();
          const tokens = Array.from(value.matchAll(/\{(\w+)\}/g), m => m[1]).sort();
          expect(tokens, code).toEqual(params ? params.split(" ") : []);
        }
      }
    });
  }

  it("prefers codes, interpolates, then falls back to text or the raw code", () => {
    const job = { stage_code: "POLLING_VIDEO", stage_text: "old", stage_params: { reel: 2, total_reels: 4 } } as const;
    expect(formatStage(job, en)).toMatch(/2.*4/);
    expect(formatStage({ ...job, stage_code: "FUTURE" as never }, en)).toBe("old");
    expect(formatStepDetail({detail_code: "FUTURE", detail: ""} as never, en)).toBe("FUTURE");
    expect(formatError(new ApiError(409, {ok:false, code:"RESUME_NOT_ALLOWED", error:"old", details:{}}), zh)).toBe(zh.error.RESUME_NOT_ALLOWED);
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  sessionStorage.clear();
  useStudioStore.getState().reset();
});

it("hydrates, ignores stale and equal revisions, handles all deltas and replaces on reconnect", () => {
  const stream = Object.assign(new EventTarget(), {close: vi.fn()});
  vi.stubGlobal("EventSource", class {
    constructor(path: string) { expect(path).toBe("/api/events"); return stream; }
  });
  function emit<K extends keyof EventMap>(type: K, data: EventMap[K]) {
    stream.dispatchEvent(new MessageEvent(type, {data: JSON.stringify(data)}));
  }
  const unsubscribe = subscribe();
  const get = useStudioStore.getState;
  const job = { id: "job_a", project_id: "prj_a", state_revision: 3, media_revision: 1 } as JobPublicDTO;
  const project = { id: "prj_a" } as ProjectDTO;
  const asset = { id: "ast_a", project_id:"prj_a" } as AssetDTO;
  const provider_status = { updated_at: "2026-12-25T08:30:00.000Z" } as ProviderStatusDTO;
  const snapshot: SnapshotPayload = {projects:[project], jobs:[job], assets:[asset], provider_status, server_time:provider_status.updated_at};
  emit("snapshot", snapshot);
  const original = get().jobs.job_a;
  expect(get()).toMatchObject({ready:true, connected:true, jobs:{job_a: job}});
  for (const state_revision of [1, 3]) {
    emit("job.updated", {job: {...job, state_revision, media_revision: 5}});
    expect(get().jobs.job_a).toBe(original);
  }
  emit("project.updated", {project:{...project, title:"Film"}});
  emit("asset.updated", {action:"upsert", asset:{...asset, name:"Hero"}});
  emit("provider.status", {provider_status:{...provider_status, updated_at:"2026-12-25T08:30:01.000Z"}});
  expect(get().projects.prj_a.title).toBe("Film");
  expect(get().assets.ast_a.name).toBe("Hero");
  expect(get().provider_status?.updated_at).toContain("01.000Z");
  expect(get().jobs.job_a).toBe(original);
  emit("job.updated", {job: {...job, state_revision:4}});
  expect(get().jobs.job_a.state_revision).toBe(4);
  emit("job.deleted", {job_id:job.id, project_id:project.id});
  emit("asset.updated", {action:"deleted",asset_id:asset.id,project_id:project.id});
  emit("project.deleted", {project_id:project.id});
  expect(get()).toMatchObject({jobs:{}, assets:{}, projects:{}});
  expect([get().jobs.job_a, get().assets.ast_a, get().projects.prj_a]).toEqual([undefined,undefined,undefined]);
  emit("snapshot",snapshot);
  stream.dispatchEvent(new Event("error"));
  expect(get().connected).toBe(false);
  expect(get().jobs.job_a).toEqual(job);
  emit("snapshot",{...snapshot,jobs:[]});
  expect(get().jobs).toEqual({});
  unsubscribe();
  expect(stream.close).toHaveBeenCalledOnce();
});

const uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const ok = (data:unknown, status = 200) => new Response(JSON.stringify(data), {status});

describe("film admission attempts", () => {
  const film = {
    mode: "direct", batch: false,
    settings: {
      title: "Crossing", script: "A ferry arrives.", duration_sec: 10, aspect_ratio: "16:9",
      director_preset: "auto", style_bible: "", protagonist: "", character_asset_id: null,
      scene_asset_id: null, cinema_mode: "native_extend", locale: "en-US",
    },
  } as const;
  const shoot = () => api.shoot("prj_film", film);
  function mockAdmissions() {
    const fetcher = vi.fn<typeof fetch>(async () => ok({ok:true, job_ids:["job_a"]}, 202));
    vi.stubGlobal("fetch", fetcher);
    const id = (index: number) => JSON.parse(String(fetcher.mock.calls[index][1]?.body)).request_id;
    return {fetcher, id};
  }

  it("coalesces concurrent shoots but starts a fresh identical film after 202, including in session storage", async () => {
    // Exercise the asynchronous digest path even in jsdom without SubtleCrypto.
    vi.stubGlobal("crypto", {
      randomUUID: crypto.randomUUID.bind(crypto),
      subtle: {digest: async () => new Uint8Array([0xab, 0xcd]).buffer},
    });
    const {fetcher, id} = mockAdmissions();
    await Promise.all([shoot(), api.shoot("prj_film", {batch:false, settings:film.settings, mode:"direct"})]);
    expect(fetcher).toHaveBeenCalledOnce();
    expect(sessionStorage.getItem("vf:admission:abcd")).toBeNull();
    await shoot();
    expect(id(0)).toMatch(uuidPattern);
    expect(id(1)).toMatch(uuidPattern);
    expect(id(1)).not.toBe(id(0));
  });

  it("reuses the original UUID after a lost film response until acceptance", async () => {
    const {fetcher, id} = mockAdmissions();
    fetcher.mockRejectedValueOnce(new TypeError("connection lost"));
    await expect(shoot()).rejects.toThrow("connection lost");
    await shoot();
    expect(id(1)).toBe(id(0));
    await shoot();
    expect(id(2)).not.toBe(id(0));
  });

  it("recovers the original jobs after a truncated 202 and rotates the UUID only after decoding them", async () => {
    vi.stubGlobal("crypto", {
      randomUUID: crypto.randomUUID.bind(crypto),
      subtle: {digest: async () => new Uint8Array([0x12, 0x34]).buffer},
    });
    const {fetcher, id} = mockAdmissions();
    const jobs = new Map<string, string[]>();
    fetcher.mockImplementation(async (_, init) => {
      const {request_id} = JSON.parse(String(init?.body));
      if (!jobs.has(request_id)) jobs.set(request_id, ["job_" + (jobs.size + 1)]);
      const body = JSON.stringify({ok:true, job_ids:jobs.get(request_id)});
      return new Response(fetcher.mock.calls.length === 1 ? body.slice(0, -1) : body, {status:202});
    });

    await expect(shoot()).rejects.toThrow();
    expect(id(0)).toMatch(uuidPattern);
    expect(sessionStorage.getItem("vf:admission:1234")).toBe(id(0));
    await expect(shoot()).resolves.toEqual({ok:true, job_ids:["job_1"]});
    expect(id(1)).toBe(id(0));
    expect(sessionStorage.getItem("vf:admission:1234")).toBeNull();
    await expect(shoot()).resolves.toEqual({ok:true, job_ids:["job_2"]});
    expect(id(2)).toMatch(uuidPattern);
    expect(id(2)).not.toBe(id(0));
  });

  it.each(["AUTH_REQUIRED", "INVALID_TOKEN"])("recovers a truncated 202 across 401 %s and re-login", async code => {
    const {fetcher, id} = mockAdmissions();
    fetcher.mockResolvedValueOnce(new Response('{"ok":true,"job_ids":["job_a"', {status:202}))
      .mockResolvedValueOnce(ok({ok:false, code, error:"Login", details:{}}, 401))
      .mockResolvedValueOnce(ok({auth_required:true, authenticated:true}));

    await expect(shoot()).rejects.toThrow();
    await expect(shoot()).rejects.toMatchObject({status:401, body:{code}});
    await api.login("new-token");
    await expect(shoot()).resolves.toEqual({ok:true, job_ids:["job_a"]});
    expect(id(0)).toMatch(uuidPattern);
    expect([id(0), id(1), id(3)]).toEqual([id(0), id(0), id(0)]);
    await shoot();
    expect(id(4)).not.toBe(id(0));
  });

  it.each([
    {ok:false, job_ids:["job_a"]}, {ok:true, job_ids:"job_a"}, {ok:true, job_ids:[]},
    {ok:true, job_ids:[null]}, {ok:true, job_ids:[""]}, {ok:true, job_ids:[{}]},
    {ok:true, job_ids:["job_a", "  "]},
  ])("keeps the UUID for an invalid 202 body %j", async body => {
    const {fetcher, id} = mockAdmissions();
    fetcher.mockResolvedValueOnce(ok(body, 202));
    await expect(shoot()).rejects.toThrow();
    await shoot();
    expect(id(1)).toBe(id(0));
  });

  it.each([401, 408, 425, 429, 500, 503, 504])("keeps the same UUID after retryable HTTP %i", async status => {
    const {fetcher, id} = mockAdmissions();
    fetcher.mockResolvedValueOnce(ok({error:"retry"}, status));
    await expect(shoot()).rejects.toMatchObject({status});
    await shoot();
    expect(id(1)).toBe(id(0));
  });

  it("keeps the UUID if the rejection body is truncated", async () => {
    const {fetcher, id} = mockAdmissions();
    fetcher.mockResolvedValueOnce(new Response('{"ok":false,', {status:422}));
    await expect(shoot()).rejects.toThrow();
    await shoot();
    expect(id(1)).toBe(id(0));
  });

  it.each([
    {status:400}, {status:403}, {status:404}, {status:409, code:"RESUME_NOT_ALLOWED"}, {status:413},
    {status:409, code:"IDEMPOTENCY_CONFLICT", retire:true}, {status:422, retire:true},
  ])("handles a rejection after an uncertain admission %j", async ({status, code, retire}) => {
    const {fetcher, id} = mockAdmissions();
    fetcher.mockResolvedValueOnce(ok({error:"Timeout"}, 504))
      .mockResolvedValueOnce(ok({ok:false, code, error:"Rejected"}, status));
    await expect(shoot()).rejects.toMatchObject({status:504});
    await expect(shoot()).rejects.toMatchObject({status});
    await shoot();
    expect(id(1)).toBe(id(0));
    if (retire) expect(id(2)).not.toBe(id(0));
    else expect(id(2)).toBe(id(0));
  });

  it.each([400, 403, 404, 409, 413, 422])("retires the UUID after a decoded HTTP %i rejection", async status => {
    const {fetcher, id} = mockAdmissions();
    fetcher.mockResolvedValueOnce(ok({ok:false, error:"Rejected"}, status));
    await expect(shoot()).rejects.toMatchObject({status});
    await shoot();
    expect(id(1)).not.toBe(id(0));
  });

  it("persists admission UUID across reload even when crypto.subtle is unavailable on plain HTTP (P1-R6-01)", async () => {
    vi.stubGlobal("crypto", {
      randomUUID: crypto.randomUUID.bind(crypto),
      getRandomValues: crypto.getRandomValues.bind(crypto),
      subtle: undefined,
    });
    const {fetcher, id} = mockAdmissions();
    fetcher.mockRejectedValueOnce(new TypeError("network lost"));
    await expect(api.shoot("prj_plain_http", film)).rejects.toThrow("network lost");
    const firstId = id(0);
    expect(firstId).toMatch(uuidPattern);

    // Simulate full page reload on plain HTTP (fresh in-memory admissions Map, preserved sessionStorage, subtle still undefined)
    vi.resetModules();
    const freshMod = await import("../api/client");
    await expect(freshMod.api.shoot("prj_plain_http", film)).resolves.toEqual({ok: true, job_ids: ["job_a"]});
    expect(id(1)).toBe(firstId);
  });
});

it("never rotates the UUID after an ambiguous admission, scopes it by path and canonical payload", async () => {
  expect(uuid()).toMatch(uuidPattern);
  const fetchMock = vi.fn<typeof fetch>().mockRejectedValueOnce(new TypeError("network"))
    .mockImplementation(async () => ok({ok:true,job_ids:["job_a"]}, 202));
  vi.stubGlobal("fetch", fetchMock);
  const body = {expected_state_revision:4, expected_resume_mode:"poll_existing"} as const;
  await expect(api.resume("job_a",body)).rejects.toThrow();
  await api.resume("job_a",{expected_resume_mode:"poll_existing",expected_state_revision:4});
  await api.resume("job_a",{...body,expected_state_revision:5});
  await api.resume("job_b",body);
  const ids = fetchMock.mock.calls.map(([,options]) => JSON.parse(String(options?.body)).request_id);
  expect(ids[0]).toMatch(uuidPattern);
  expect(ids[0]).toBe(ids[1]);
  expect(new Set(ids).size).toBe(3);
});

it("omits masks without accidentally clearing secret lists or dropping explicit nulls", async () => {
  const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(ok({}));
  vi.stubGlobal("fetch", fetchMock);
  await api.saveSettings({gemini:{keys:["********"],proxies:[]}, video:{api_key:"********",model:"video"}, llm:{api_base:null}});
  expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({gemini:{proxies:[]}, video:{model:"video"},llm:{api_base:null}});
});

it("preserves structured error details and signals a protected 401", async () => {
  const body = {ok:false, code:"AUTH_REQUIRED",error:"Login",details:{}};
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(ok(body,401)));
  const listener = vi.fn();
  window.addEventListener("vf:unauthorized",listener,{once:true});
  await expect(api.projects()).rejects.toMatchObject({status:401, body});
  expect(listener).toHaveBeenCalledOnce();
});

describe("chunked upload content-based identity across file reselection and reload (P1-R4-08)", () => {
  const uploadMeta = { context: "demo", voice: "zh-CN-XiaoxiaoNeural", locale: "zh-CN" as const, show_hud: true };

  function uploadIdsFrom(fetcher: ReturnType<typeof vi.fn<typeof fetch>>, callIndex: number) {
    const form = fetcher.mock.calls[callIndex][1]?.body as FormData;
    return { upload_id: String(form.get("upload_id")), request_id: String(form.get("request_id")) };
  }

  it("reuses upload_id and request_id when reselecting a new File instance with identical bytes after truncated 202 and 401", async () => {
    const fetcher = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response('{"ok":true,', { status: 202 }))
      .mockResolvedValueOnce(ok({ ok: false, code: "AUTH_REQUIRED", error: "Login", details: {} }, 401))
      .mockResolvedValueOnce(ok({ ok: true, job_ids: ["job_reselect"] }, 202));
    vi.stubGlobal("fetch", fetcher);

    const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const fileAttempt1 = new File([bytes], "screen-demo.mp4", { type: "video/mp4" });
    await expect(api.upload("prj_reselect", fileAttempt1, uploadMeta)).rejects.toThrow();

    // Simulate user re-selecting the exact same recording after session expiration (brand-new File object)
    const fileAttempt2 = new File([new Uint8Array(bytes)], "screen-demo.mp4", { type: "video/mp4" });
    await expect(api.upload("prj_reselect", fileAttempt2, uploadMeta)).rejects.toMatchObject({ status: 401 });

    // After re-login, user re-selects the same recording a third time -> exact same upload_id & request_id!
    const fileAttempt3 = new File([new Uint8Array(bytes)], "screen-demo.mp4", { type: "video/mp4" });
    const res = await api.upload("prj_reselect", fileAttempt3, uploadMeta);
    expect(res).toEqual({ ok: true, job_ids: ["job_reselect"] });

    const a = uploadIdsFrom(fetcher, 0);
    const b = uploadIdsFrom(fetcher, 1);
    const c = uploadIdsFrom(fetcher, 2);
    expect(b).toEqual(a);
    expect(c).toEqual(a);
  });

  it("restores upload_id and request_id from sessionStorage after reload when reselecting the same file", async () => {
    const fetcher = vi.fn<typeof fetch>()
      .mockRejectedValueOnce(new TypeError("network"))
      .mockResolvedValueOnce(ok({ ok: true, job_ids: ["job_reloaded"] }, 202));
    vi.stubGlobal("fetch", fetcher);

    const bytes = new Uint8Array([9, 8, 7, 6, 5, 4, 3, 2]);
    await expect(api.upload("prj_reload_up", new File([bytes], "reload.mp4"), uploadMeta)).rejects.toThrow();
    const first = uploadIdsFrom(fetcher, 0);

    // Re-import client module cleanly (fresh in-memory Map, preserved sessionStorage) to simulate full page reload!
    vi.resetModules();
    const freshMod = await import("../api/client");
    const res = await freshMod.api.upload("prj_reload_up", new File([new Uint8Array(bytes)], "reload.mp4"), uploadMeta);
    expect(res).toEqual({ ok: true, job_ids: ["job_reloaded"] });
    expect(uploadIdsFrom(fetcher, 1)).toEqual(first);
  });

  it("assigns distinct upload_id and request_id for different bytes with the same filename and size", async () => {
    const fetcher = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(ok({ ok: true, job_ids: ["job_f1"] }, 202))
      .mockResolvedValueOnce(ok({ ok: true, job_ids: ["job_f2"] }, 202));
    vi.stubGlobal("fetch", fetcher);

    const f1 = new File([new Uint8Array([10, 20, 30, 40])], "same-name.mp4");
    const f2 = new File([new Uint8Array([99, 88, 77, 66])], "same-name.mp4");
    await api.upload("prj_diff", f1, uploadMeta);
    await api.upload("prj_diff", f2, uploadMeta);

    const id1 = uploadIdsFrom(fetcher, 0);
    const id2 = uploadIdsFrom(fetcher, 1);
    expect(id2.upload_id).not.toBe(id1.upload_id);
    expect(id2.request_id).not.toBe(id1.request_id);
  });

  it("fingerprints all bytes incrementally so an interrupted >64 MiB upload never mixes chunks with another recording (P1-R5-01)", async () => {
    const size = 65 * 1024 * 1024; // > 64 MiB (exceeds old 3-window sampling threshold)
    const bytesA = new Uint8Array(size);
    const bytesB = new Uint8Array(size);
    // Change ONLY bytes at 2 MiB and 4 MiB (completely outside head/mid/tail 1 MiB windows!)
    bytesB[2 * 1024 * 1024] = 0x5a;
    bytesB[4 * 1024 * 1024] = 0xa5;

    const fileA = new File([bytesA], "large-demo.mp4", { type: "video/mp4" });
    const fileB = new File([bytesB], "large-demo.mp4", { type: "video/mp4" });

    const seenCalls: Array<{ chunkIndex: string; uploadId: string; requestId: string }> = [];
    let callCount = 0;
    const fetcher = vi.fn<typeof fetch>(async (_url, init) => {
      callCount += 1;
      const form = init?.body as FormData;
      const chunkIndex = String(form.get("chunk_index"));
      const totalChunks = Number(form.get("total_chunks"));
      const uploadId = String(form.get("upload_id"));
      const requestId = String(form.get("request_id"));
      seenCalls.push({ chunkIndex, uploadId, requestId });

      // Recording A: chunk 0 succeeds, chunk 1 fails with 401 AUTH_REQUIRED
      if (callCount === 1) {
        return ok({ ok: true, received_chunks: 1, total_chunks: totalChunks, received_bytes: 3_145_728, complete: false, upload_id: uploadId });
      }
      if (callCount === 2) {
        return ok({ ok: false, code: "AUTH_REQUIRED", error: "Login", details: {} }, 401);
      }
      // Recording B: completes cleanly across all chunks
      if (Number(chunkIndex) === totalChunks - 1) {
        return ok({ ok: true, job_ids: ["job_large_b"] }, 202);
      }
      return ok({
        ok: true,
        received_chunks: Number(chunkIndex) + 1,
        total_chunks: totalChunks,
        received_bytes: (Number(chunkIndex) + 1) * 3_145_728,
        complete: false,
        upload_id: uploadId,
      });
    });
    vi.stubGlobal("fetch", fetcher);

    await expect(api.upload("prj_large_mix", fileA, uploadMeta)).rejects.toMatchObject({ status: 401 });
    const uploadA = seenCalls[0];
    expect(uploadA.chunkIndex).toBe("0");

    // Reauthenticate and select Recording B (same name & 65 MiB size, different bytes at 2 MiB & 4 MiB)
    const resB = await api.upload("prj_large_mix", fileB, uploadMeta);
    expect(resB).toEqual({ ok: true, job_ids: ["job_large_b"] });

    const firstCallOfB = seenCalls[2];
    expect(firstCallOfB.chunkIndex).toBe("0");
    expect(firstCallOfB.uploadId).not.toBe(uploadA.uploadId);
    expect(firstCallOfB.requestId).not.toBe(uploadA.requestId);
  });
});
