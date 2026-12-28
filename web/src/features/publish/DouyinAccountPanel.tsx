import { useEffect, useRef, useState } from 'react'
import { KeyRound, QrCode, ShieldCheck, Unlink } from 'lucide-react'
import { api, ApiError } from '../../api/client'
import { useStudioStore } from '../../api/sse'
import type { DouyinLoginSessionDTO, PublishAccountPublicDTO } from '../../api/types'
import { Button, Toast } from '../../design/primitives'
import { useI18n } from '../../i18n'
import './publish.css'

export function useAccountStatus() {
  const { t } = useI18n()
  return {
    ready: t('可发布', 'Ready'),
    expired: t('登录过期', 'Expired'),
    needs_verification: t('需手动验证', 'Verification required'),
  }
}

function active(session: DouyinLoginSessionDTO) {
  return ['starting', 'qr_ready', 'scanned'].includes(session.status)
}

function Countdown({ expires }: { expires: string }) {
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [])
  return <span className="badge">{Math.max(0, Math.ceil((Date.parse(expires) - now) / 1000))} s</span>
}

export function DouyinAccountPanel() {
  const { t, locale, formatError, catalog } = useI18n()
  const status = useAccountStatus()
  const accounts = useStudioStore(s => s.publishAccounts)
  const capabilities = useStudioStore(s => s.publishCapabilities)
  const [label, setLabel] = useState('')
  const [session, setSession] = useState<DouyinLoginSessionDTO>()
  const [importOpen, setImportOpen] = useState(false)
  const [importTarget, setImportTarget] = useState<PublishAccountPublicDTO>()
  const [rawSession, setRawSession] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  const [errorSource, setErrorSource] = useState<'login' | 'import' | 'other'>('other')
  const [confirm, setConfirm] = useState<string>()
  const mounted = useRef(false)
  const pending = useRef<string | null>(null)
  const locked = busy || !!session
  const unavailable = capabilities && (!capabilities.playwright_available || !capabilities.chromium_available)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      setRawSession('')
      if (pending.current) void api.cancelDouyinLogin(pending.current).catch(() => {})
    }
  }, [])

  function update(next: DouyinLoginSessionDTO) {
    const running = active(next)
    pending.current = running ? next.id : null
    setSession(running ? next : undefined)
    if (next.status === 'succeeded') setLabel('')
    if (next.status === 'failed' || next.status === 'expired') {
      setErrorSource('login')
      setError(next.error_code ?? next.error ?? (next.status === 'expired' ? 'LOGIN_SESSION_NOT_FOUND' : 'INTERNAL_ERROR'))
    } else {
      setError(undefined)
      setErrorSource('other')
    }
  }

  useEffect(() => {
    if (!session || busy) return
    const id = session.id
    let disposed = false
    // Schedule after each response so a slow poll cannot overtake a newer one.
    let timer = window.setTimeout(poll, 1500)
    async function poll() {
      try {
        const next = await api.douyinLogin(id)
        if (!disposed) update(next)
      } catch (e) {
        if (disposed) return
        setErrorSource('login')
        setError(e)
        if (e instanceof ApiError && e.status === 404) {
          pending.current = null
          setSession(undefined)
        } else timer = window.setTimeout(poll, 1500)
      }
    }
    return () => { disposed = true; window.clearTimeout(timer) }
  }, [session, busy])

  async function run(action: () => Promise<void>, source: 'login' | 'import' | 'other' = 'other') {
    setBusy(true)
    setConfirm(undefined)
    setError(undefined)
    setErrorSource(source)
    try { await action() } catch (e) { setErrorSource(source); setError(e) } finally { setBusy(false) }
  }

  function login(account?: PublishAccountPublicDTO) {
    setImportOpen(false)
    setImportTarget(undefined)
    setRawSession('')
    return run(async () => {
      const next = await api.startDouyinLogin(account ? { account_id: account.id } : label.trim() ? { label: label.trim() } : {})
      if (mounted.current) update(next)
      else if (active(next)) await api.cancelDouyinLogin(next.id)
    }, 'login')
  }

  function openImport(account?: PublishAccountPublicDTO) {
    setImportTarget(account)
    setImportOpen(true)
    setRawSession('')
    setError(undefined)
    setConfirm(undefined)
  }

  function closeImport() {
    setImportOpen(false)
    setImportTarget(undefined)
    setRawSession('')
  }

  function submitImport() {
    const trimmed = rawSession.trim()
    if (!trimmed) return
    return run(async () => {
      const body = importTarget
        ? { account_id: importTarget.id, raw_session: trimmed }
        : label.trim()
          ? { label: label.trim(), raw_session: trimmed }
          : { raw_session: trimmed }
      try {
        await api.importDouyinSession(body)
        if (!mounted.current) return
        setImportOpen(false)
        setImportTarget(undefined)
        if (!importTarget) setLabel('')
      } finally {
        // Always wipe sensitive cookie material from React state & textarea even on failure!
        if (mounted.current) setRawSession('')
      }
    }, 'import')
  }

  function renderError(err: unknown): string {
    const code = typeof err === 'string' ? err : err instanceof ApiError ? err.body.code : undefined
    if (code === 'DOUYIN_VERIFICATION_REQUIRED') {
      if (errorSource === 'login') {
        return t(
          '抖音对服务器环境触发了二次安全/短信验证。请改用「导入登录态」：先在本机浏览器登录 creator.douyin.com，再粘贴 Cookie 绑定。',
          'Douyin required secondary SMS/security verification on this server. Use "Import session" after signing in at creator.douyin.com in your local browser.',
        )
      }
      if (errorSource === 'import') {
        return t(
          '抖音仍要求安全验证，请先在本机浏览器打开 creator.douyin.com/creator-micro/home 完成验证后重新复制完整 Cookie 导入。',
          'Douyin still requires verification. Open creator.douyin.com/creator-micro/home locally, finish verification, and import fresh cookies.',
        )
      }
    }
    return formatError(err)
  }

  return <section className="stack dy-accounts">
    <h3 className="row"><QrCode/>{t('抖音账号', 'Douyin accounts')}</h3>
    {unavailable && <Toast>{catalog.error.DOUYIN_RUNTIME_UNAVAILABLE}</Toast>}
    {session ? <div className="dy-card dy-login stack">
      <div className="row between">
        <strong role="status">{session.status === 'scanned' ? t('已扫码，请在手机上确认', 'Scanned. Confirm on your phone.')
          : session.status === 'qr_ready' ? t('请用抖音扫码登录', 'Scan with Douyin to sign in')
          : t('正在获取二维码…', 'Preparing QR code…')}</strong>
        <Countdown expires={session.expires_at}/>
      </div>
      {session.label && <span className="muted">{session.label}</span>}
      {session.qr_url && <img alt={t('抖音登录二维码', 'Douyin sign-in QR code')}
        src={'/api/publish/douyin/login-sessions/' + encodeURIComponent(session.id) + '/qr?v=' + encodeURIComponent(session.qr_updated_at ?? '')}/>}
      <Button disabled={busy} onClick={() => run(async () => update(await api.cancelDouyinLogin(session.id)))}>
        {t('取消登录', 'Cancel sign-in')}
      </Button>
    </div> : <div className="row dy-bind">
      <label>{t('账号备注（选填）', 'Account label (optional)')}
        <input value={label} maxLength={60} disabled={busy} onChange={e => setLabel(e.target.value)}/>
      </label>
      <Button className="primary" disabled={busy || !!unavailable} onClick={() => login()}>
        <QrCode/>{t('扫码绑定', 'Link with QR code')}
      </Button>
      <Button disabled={busy || !!unavailable} onClick={() => openImport()}>
        <KeyRound/>{t('导入登录态', 'Import session')}
      </Button>
    </div>}
    {importOpen && !session && <div className="dy-card dy-import stack">
      <div className="row between">
        <strong>{importTarget
          ? t(`导入更新登录态 · ${importTarget.label}`, `Refresh session · ${importTarget.label}`)
          : t('导入本机浏览器登录态（Cookie）', 'Import local browser session (Cookie)')}</strong>
      </div>
      <small className="muted">{t(
        '在本机浏览器登录 creator.douyin.com 后，按 F12 → 网络（Network）复制任意接口请求头中的 Cookie，或用 Cookie-Editor 导出 JSON 粘贴到下方。服务器仅做即时有效性校验，并以独立私有文件权限（0600）隔离保存。',
        'Sign in to creator.douyin.com in your browser, then paste either the Cookie request header from DevTools Network or Cookie-Editor JSON below. Credentials are validated immediately and stored in a private 0600 file.',
      )}</small>
      <label>{t('抖音 Cookie 或 storage_state JSON', 'Douyin Cookie or storage_state JSON')}
        <textarea
          value={rawSession}
          disabled={busy}
          autoComplete="off"
          spellCheck={false}
          placeholder={t('粘贴 Cookie: sessionid=...; ttwid=... 或 Cookie-Editor JSON 数组', 'Paste Cookie header or Cookie-Editor JSON array')}
          onChange={e => setRawSession(e.target.value)}
        />
      </label>
      <div className="row">
        <Button className="primary" disabled={busy || !rawSession.trim()} onClick={() => submitImport()}>
          {t('校验并绑定', 'Verify & bind')}
        </Button>
        <Button disabled={busy} onClick={closeImport}>{t('取消', 'Cancel')}</Button>
      </div>
    </div>}
    {busy && <span role="status">{t('处理中…', 'Working…')}</span>}
    {error != null && <Toast>{renderError(error)}</Toast>}
    {Object.values(accounts).map(account => <article className="dy-card stack" key={account.id}>
      <div className="row between">
        <strong>{account.label}</strong>
        <span className="badge" data-state={account.status}>{status[account.status]}</span>
      </div>
      <span>{account.platform_nickname && account.platform_nickname + ' · '}UID {account.platform_uid}</span>
      <small className="muted">{t('上次校验', 'Last verified')} · {account.last_verified_at
        ? new Date(account.last_verified_at).toLocaleString(locale) : t('尚未校验', 'Never')}</small>
      {account.status === 'needs_verification' && <p className="amber">{t(
        '抖音要求进行二次安全或短信验证，请重新扫码或通过「导入更新」刷新本机登录态。',
        'Douyin requires SMS or security verification. Re-scan or use "Import update" with fresh local browser cookies.',
      )}</p>}
      <div className="row">
        <Button disabled={locked || !!unavailable} onClick={() => run(async () => { await api.verifyPublishAccount(account.id) })}>
          <ShieldCheck/>{t('校验登录', 'Verify sign-in')}
        </Button>
        <Button disabled={locked || !!unavailable} onClick={() => login(account)}>{t('重新扫码', 'Scan again')}</Button>
        <Button disabled={locked || !!unavailable} onClick={() => openImport(account)}>{t('导入更新', 'Import update')}</Button>
        {confirm === account.id ? <>
          <Button className="danger" disabled={locked} onClick={() => run(async () => { await api.deletePublishAccount(account.id) })}>
            {t('确认解绑', 'Confirm unlink')}
          </Button>
          <Button onClick={() => setConfirm(undefined)}>{t('取消', 'Cancel')}</Button>
        </> : <Button className="danger" disabled={locked} onClick={() => setConfirm(account.id)}>
          <Unlink/>{t('解绑', 'Unlink')}
        </Button>}
      </div>
    </article>)}
  </section>
}
