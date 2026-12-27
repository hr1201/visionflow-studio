import { create } from "zustand";
import type { AssetDTO, EventMap, JobPublicDTO, ProjectDTO, ProviderStatusDTO } from "./types";
import { api } from "./client";

interface StudioState {
  projects: Record<string, ProjectDTO>;
  jobs: Record<string, JobPublicDTO>;
  assets: Record<string, AssetDTO>;
  provider_status: ProviderStatusDTO | null;
  ready: boolean;
  connected: boolean;
  reset: () => void;
}

const empty = () => ({
  projects: {}, jobs: {}, assets: {}, provider_status: null,
  ready: false, connected: false,
});

export const useStudioStore = create<StudioState>(set => ({
  ...empty(), reset: () => set(empty()),
}));

function index<T extends { id: string }>(items: T[]): Record<string,T> {
  return Object.fromEntries(items.map(item => [item.id, item]));
}

function without<T>(items: Record<string,T>, id: string) {
  const next = { ...items };
  delete next[id];
  return next;
}

const set = useStudioStore.setState;
const apply: { [K in keyof EventMap]: (payload: EventMap[K]) => void } = {
  snapshot: ({ projects, assets, jobs, provider_status }) =>
    set({
      projects: index(projects), assets: index(assets), jobs: index(jobs),
      provider_status, ready: true, connected: true,
    }),
  "job.updated": ({ job }) => set(state => {
    const current = state.jobs[job.id];
    if (current && current.state_revision >= job.state_revision) return state;
    return { jobs: { ...state.jobs, [job.id]: job } };
  }),
  "job.deleted": ({ job_id }) => set(state => ({ jobs: without(state.jobs, job_id) })),
  "project.updated": ({ project }) => set(state => ({
    projects: { ...state.projects, [project.id]: project },
  })),
  "project.deleted": ({ project_id }) => set(state => ({
    projects: without(state.projects, project_id),
    assets: index(Object.values(state.assets).filter(item => item.project_id !== project_id)),
    jobs: index(Object.values(state.jobs).filter(item => item.project_id !== project_id)),
  })),
  "asset.updated": event => set(state => ({
    assets: event.action === "deleted"
      ? without(state.assets, event.asset_id)
      : { ...state.assets, [event.asset.id]: event.asset },
  })),
  "provider.status": ({ provider_status }) => set({ provider_status }),
  ping: () => {},
};

export function subscribe() {
  let disposed = false;
  let stream: EventSource;
  let retry: number | undefined;

  function connect() {
    const source = new EventSource("/api/events");
    stream = source;
    function listen<K extends keyof EventMap>(type: K) {
      source.addEventListener(type, event => {
        if (disposed || stream !== source) return;
        const payload: EventMap[K] = JSON.parse((event as MessageEvent).data);
        apply[type](payload);
      });
    }
    for (const type of Object.keys(apply) as Array<keyof EventMap>) listen(type);
    source.addEventListener("error", () => {
      if (disposed || stream !== source) return;
      set({ connected: false });
      // Native EventSource honors the server's retry interval and reconnects
      // with a full snapshot. HTTP errors such as 401 can permanently close it.
      if (source.readyState === EventSource.CLOSED && retry === undefined) {
        retry = window.setTimeout(async () => {
          const auth = await api.me().catch(() => null);
          if (disposed) return;
          retry = undefined;
          if (auth?.auth_required && !auth.authenticated) {
            window.dispatchEvent(new Event("vf:unauthorized"));
          } else connect();
        }, 3000);
      }
    });
  }
  connect();
  return () => {
    disposed = true;
    window.clearTimeout(retry);
    stream.close();
    set({ connected: false });
  };
}
