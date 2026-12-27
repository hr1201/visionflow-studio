import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { ErrorCode, JobPublicDTO, JobStepDTO, Locale, Params, WireLocaleCatalog } from "../api/types";
import { ApiError } from "../api/client";
import zhCN from "./zh-CN";
import enUS from "./en-US";

type Stage = Pick<JobPublicDTO, "stage_code" | "stage_params" | "stage_text">;
type Detail = Pick<JobStepDTO, "detail_code" | "detail_params" | "detail">;

function interpolate(template: string, params: Params, catalog: WireLocaleCatalog) {
  return template.replace(/\{(\w+)\}/g, (_, key: string) => {
    const value = params[key];
    if (value == null) return "";
    if (key === "error_code") return catalog.error[value as ErrorCode] || String(value);
    return String(value);
  }).trim();
}

export function formatStage(job: Stage, catalog: WireLocaleCatalog = zhCN) {
  const template = catalog.stage[job.stage_code];
  return template ? interpolate(template, job.stage_params, catalog) : job.stage_text || job.stage_code;
}

export function formatStepDetail(step: Detail, catalog: WireLocaleCatalog = zhCN) {
  const template = catalog.step[step.detail_code];
  return template ? interpolate(template, step.detail_params, catalog) : step.detail || step.detail_code;
}

export function formatError(error: unknown, catalog: WireLocaleCatalog = zhCN): string {
  const failure = error instanceof ApiError ? error.body : error;
  if (typeof failure === "string") return catalog.error[failure as ErrorCode] || failure;
  if (failure && typeof failure === "object") {
    const e = failure as { code?: ErrorCode; error_code?: ErrorCode; error?: string };
    const code = e.error_code ?? e.code;
    if (code) return catalog.error[code] || e.error || code;
    if (e.error) return e.error;
  }
  if (error instanceof TypeError) {
    return catalog === zhCN ? "无法连接服务，请检查网络。" : "Cannot reach the service. Check your connection.";
  }
  return error instanceof Error && error.message ? error.message : catalog.error.INTERNAL_ERROR;
}

const key = "vf:locale";
function readLocale(): Locale {
  try {
    if (localStorage.getItem(key) === "en-US") return "en-US";
  } catch {
    // Browser storage may be unavailable in private mode.
  }
  return "zh-CN";
}

function makeContext(locale: Locale, setLocale: (locale: Locale) => void) {
  const catalog: WireLocaleCatalog = locale === "zh-CN" ? zhCN : enUS;
  return {
    locale, setLocale, catalog,
    t: (zh: string, en: string) => locale === "zh-CN" ? zh : en,
    formatStage: (job: Stage) => formatStage(job, catalog),
    formatStepDetail: (step: Detail) => formatStepDetail(step, catalog),
    formatError: (error: unknown) => formatError(error, catalog),
  };
}

const LocaleContext = createContext(makeContext("zh-CN", () => {}));
export const useI18n = () => useContext(LocaleContext);

export function LocaleProvider({children}: {children: ReactNode}) {
  const [locale, setLocale] = useState<Locale>(readLocale);
  const value = useMemo(() => makeContext(locale, setLocale), [locale]);
  useEffect(() => {
    document.documentElement.lang = locale;
    try {
      localStorage.setItem(key, locale);
    } catch {
      // Switching language still works for this page.
    }
  }, [locale]);
  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>;
}
