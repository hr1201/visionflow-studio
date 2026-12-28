import { useRef, useState } from 'react'
import { History, QrCode, Send, Sparkles, X } from 'lucide-react'
import { api } from '../../api/client'
import { useStudioStore } from '../../api/sse'
import type { DouyinCopy, JobPublicDTO, PublishFraming, PublishJobPublicDTO, PublishMode, PublishResolution } from '../../api/types'
import { Button, Modal, Tabs, Toast } from '../../design/primitives'
import { useI18n } from '../../i18n'
import { DouyinAccountPanel, useAccountStatus } from './DouyinAccountPanel'
import './publish.css'

export function DouyinPublishAction({ displayed, archived }: { displayed: JobPublicDTO; archived: boolean }) {
  const enabled = useStudioStore(s => s.publishCapabilities?.effective_enabled)
  const { t } = useI18n()
  const [release, setRelease] = useState<JobPublicDTO>()
  if (!enabled || archived || !displayed.media_url || displayed.media_revision < 1) return null
  return <>
    <Button onClick={() => setRelease(displayed)}><Send/>{t('发抖音', 'Publish to Douyin')}</Button>
    {release && <DouyinPublishModal job={release} onClose={() => setRelease(undefined)}/>}
  </>
}

const beijing = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit',
  hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
})

function scheduleUTC(local: string) {
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/.test(local)) return null
  const date = new Date(local)
  if (!Number.isFinite(date.getTime())) return null
  // Reject a skipped local hour during a daylight-saving transition.
  const wallTime = new Date(date.getTime() - date.getTimezoneOffset() * 60000)
  if (wallTime.toISOString().slice(0, 16) !== local) return null
  return date.toISOString().slice(0, 16) + ':00Z'
}

function parseTags(raw: string) {
  const seen = new Set<string>()
  return raw.split(/[\s#,，]+/).filter(tag => {
    const key = tag.toLowerCase()
    if (!tag || seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function HistoryItem({ item }: { item: PublishJobPublicDTO }) {
  const { t, catalog, locale, formatError } = useI18n()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  async function resolve(resolution?: PublishResolution) {
    setBusy(true)
    setError(undefined)
    try {
      if (resolution) await api.reconcilePublish(item.id, { resolution })
      else await api.cancelPublish(item.id)
    } catch (e) { setError(e) } finally { setBusy(false) }
  }
  const check = item.status === 'needs_reconciliation'
  const modes = { draft: t('草稿', 'Draft'), scheduled: t('定时发布', 'Scheduled'), immediate: t('立即发布', 'Immediate') }
  return <article className="stack dy-card" data-state={item.status}>
    <div className="row between">
      <strong>{item.title} · v{item.source_media_revision}</strong>
      <span className="badge" data-state={item.status}>{catalog.publishStatus[item.status]}</span>
    </div>
    <small className="muted">{item.account_label} · {modes[item.mode]} · <time dateTime={item.created_at}>
      {new Date(item.created_at).toLocaleString(locale)}</time></small>
    {item.schedule_at && <small>{t('北京时间 (UTC+8)', 'Beijing time (UTC+8)')} · {beijing.format(new Date(item.schedule_at))}</small>}
    <div className="row between">
      <span>{catalog.publishStage[item.stage_code]}</span>
      <span>{item.progress}%</span>
    </div>
    <progress max={100} value={item.progress} aria-label={catalog.publishStage[item.stage_code]}/>
    {item.error_code && item.error_code !== 'NEEDS_RECONCILIATION' &&
      <p className="amber">{formatError(item.error_code)}</p>}
    {item.has_diagnostic_screenshot && item.screenshot_url &&
      <img className="dy-diagnostic" alt={t('诊断截图', 'Diagnostic screenshot')}
        src={'/api/publish/jobs/' + encodeURIComponent(item.id) + '/screenshot?v=' + item.state_revision}/>}
    {['queued', 'preparing', 'uploading'].includes(item.status) &&
      <Button disabled={busy} onClick={() => resolve()}>{t('取消发布', 'Cancel submission')}</Button>}
    {check && <>
      <h3>{t('对账确认', 'Reconcile submission')}</h3>
      <p>{t('提交结果不确定。请先在抖音创作者中心核对账号、标题和时间，避免重复发布。',
        'The outcome is uncertain. Check the account, title and time in Douyin Creator Center before retrying.')}</p>
      <div className="row">
        <Button disabled={busy} onClick={() => resolve('confirmed_published')}>{t('已确认发布成功', 'Confirm published')}</Button>
        <Button disabled={busy} className="danger" onClick={() => resolve('confirmed_not_published')}>
          {t('确认未发布，解锁重发', 'Confirm not published and unlock retry')}
        </Button>
      </div>
    </>}
    {error != null && <Toast>{formatError(error)}</Toast>}
  </article>
}

export function DouyinPublishModal({ job, onClose }: { job: JobPublicDTO; onClose: () => void }) {
  const { t, formatError, catalog } = useI18n()
  const status = useAccountStatus()
  const accounts = useStudioStore(s => s.publishAccounts)
  const jobs = useStudioStore(s => s.publishJobs)
  const history = Object.values(jobs).filter(item => item.source_job_id === job.id)
    .sort((a, b) => b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id))
  const [accountId, setAccountId] = useState(() => Object.values(accounts).find(a => a.status === 'ready')?.id ?? '')
  const account = accounts[accountId]
  const [manage, setManage] = useState(false)
  const [mode, setMode] = useState<PublishMode>('draft')
  const [framing, setFraming] = useState<PublishFraming>('original')
  const [local, setLocal] = useState('')
  const [title, setTitle] = useState(() => Array.from(job.title).slice(0, 30).join(''))
  const [description, setDescription] = useState('')
  const [tags, setTags] = useState('')
  const [suggestion, setSuggestion] = useState<DouyinCopy>()
  const [writing, setWriting] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [accepted, setAccepted] = useState(false)
  const [error, setError] = useState<unknown>()
  const dirty = useRef(false)

  const hashtags = parseTags(tags)
  const invalidTags = hashtags.length > 5 || hashtags.some(tag => Array.from(tag).length > 20)
  const titleLength = Array.from(title).length
  const descriptionLength = Array.from(description).length
  const schedule = mode === 'scheduled' ? scheduleUTC(local) : null
  const unresolvedForSelection = !!account && history.some(
    h => h.account_id === account.id
      && h.source_media_revision === job.media_revision
      && ['queued', 'preparing', 'uploading', 'submitting', 'needs_reconciliation'].includes(h.status),
  )
  const valid = account?.status === 'ready' && !unresolvedForSelection && title.trim() && titleLength <= 30 && descriptionLength <= 300
    && !invalidTags && (mode !== 'scheduled' || schedule)

  function applyCopy(copy: DouyinCopy) {
    setTitle(copy.title)
    setDescription(copy.description)
    setTags(copy.hashtags.join(' '))
    setSuggestion(undefined)
    dirty.current = false
  }

  async function generate() {
    setWriting(true)
    setError(undefined)
    setSuggestion(undefined)
    try {
      const copy = await api.draftDouyinCopy(job.id, job.media_revision)
      if (dirty.current) setSuggestion(copy)
      else applyCopy(copy)
    } catch (e) { setError(e) } finally { setWriting(false) }
  }

  async function submit() {
    if (!valid || writing || submitting) return
    setSubmitting(true)
    setError(undefined)
    try {
      await api.publishDouyin(job.id, {
        media_revision: job.media_revision, account_id: accountId, mode, framing, schedule_at: schedule,
        title: title.trim(), description: description.trim(), hashtags,
      })
      setAccepted(true)
    } catch (e) { setError(e) } finally { setSubmitting(false) }
  }

  const submitLabel = {
    draft: t('确认存入草稿箱', 'Save to Douyin drafts'),
    scheduled: t('确认定时发布', 'Confirm schedule'),
    immediate: t('确认立即发布', 'Confirm and publish now'),
  }

  return <Modal title={t('发抖音', 'Publish to Douyin')} onClose={onClose}>
    <div className="dy-release row"><span className="badge">v{job.media_revision}</span><strong>{job.title}</strong></div>
    {accepted ? <div className="row between">
      <span className="cyan" role="status">{t('发布请求已受理', 'Submission accepted')}</span>
      <Button onClick={() => setAccepted(false)}>{t('新建发布', 'New submission')}</Button>
    </div> : <fieldset className="stack dy-editor" disabled={submitting}>
      <div className="row dy-bind">
        <label>{t('发布账号', 'Douyin account')}
          <select value={account?.id ?? ''} onChange={e => setAccountId(e.target.value)}>
            <option value="" disabled>{t('请选择可发布的账号', 'Select a ready account')}</option>
            {Object.values(accounts).map(a =>
              <option key={a.id} value={a.id} disabled={a.status !== 'ready'}>{a.label} · {a.platform_uid} · {status[a.status]}</option>)}
          </select>
        </label>
        <Button aria-expanded={manage} onClick={() => setManage(!manage)}>
          <QrCode/>{t('绑定 / 重新扫码', 'Link / scan again')}
        </Button>
      </div>
      {manage && <DouyinAccountPanel/>}
      <div className="row between">
        <h3>{t('发布文案', 'Post details')}</h3>
        <Button disabled={writing} onClick={generate}><Sparkles/>{writing ? t('生成中…', 'Writing…') :
          t('AI 生成抖音文案', 'Generate Douyin copy with AI')}</Button>
      </div>
      {suggestion && <div className="dy-card stack">
        <strong>{suggestion.title}</strong>
        <p>{suggestion.description}</p>
        <span className="cyan">{suggestion.hashtags.map(tag => '#' + tag).join(' ')}</span>
        <div className="row">
          <Button onClick={() => applyCopy(suggestion)}>{t('覆盖当前文案', 'Replace my edits')}</Button>
          <Button onClick={() => setSuggestion(undefined)}>{t('保留我的修改', 'Keep my edits')}</Button>
        </div>
      </div>}
      <label>{t('标题', 'Title')} <small className="muted">{titleLength}/30</small>
        <input value={title} aria-invalid={!title.trim() || titleLength > 30}
          onChange={e => { dirty.current = true; setTitle(e.target.value) }}/>
      </label>
      <label>{t('描述', 'Description')} <small className="muted">{descriptionLength}/300</small>
        <textarea rows={3} value={description} aria-invalid={descriptionLength > 300}
          onChange={e => { dirty.current = true; setDescription(e.target.value) }}/>
      </label>
      <label>{t('#话题', 'Hashtags')} <small className="muted">{hashtags.length}/5</small>
        <input value={tags} aria-invalid={invalidTags}
          placeholder={t('用空格分隔，每个话题最多 20 字', 'Separate with spaces, up to 20 characters each')}
          onChange={e => { dirty.current = true; setTags(e.target.value) }}/>
      </label>
      {invalidTags && <Toast>{t('最多 5 个话题，每个话题最多 20 字。', 'Use up to 5 hashtags of 20 characters each.')}</Toast>}
      {!!hashtags.length && <div className="row dy-tags">
        {hashtags.map(tag => <Button key={tag} aria-label={t('移除', 'Remove') + ' #' + tag} onClick={() => {
          dirty.current = true
          setTags(hashtags.filter(other => other !== tag).join(' '))
        }}>#{tag}<X size={13}/></Button>)}
      </div>}
      <div className="dy-options stack">
        <h3>{t('画幅', 'Framing')}</h3>
        <Tabs<PublishFraming> value={framing} onChange={setFraming} items={[
          ['original', t('保持原画幅', 'Keep original')],
          ['letterbox_9_16', t('9:16 电影黑边竖屏 1080×1920', '9:16 letterbox · 1080×1920')],
        ]}/>
        {framing === 'letterbox_9_16' && <small className="muted">
          {t('已是 9:16 的竖屏视频将保留原画幅。原成片不会被修改。', 'Existing 9:16 videos keep their framing. The original release stays unchanged.')}
        </small>}
      </div>
      <div className="dy-options stack">
        <h3>{t('发布方式', 'Publish mode')}</h3>
        <Tabs<PublishMode> value={mode} onChange={setMode} items={[
          ['draft', t('存草稿箱（推荐）', 'Draft (recommended)')],
          ['scheduled', t('定时发布', 'Schedule')],
          ['immediate', t('立即发布', 'Publish now')],
        ]}/>
        {mode === 'scheduled' && <>
          <label>{t('定时时间（浏览器本地时间）', 'Schedule time (browser local time)')}
            <input type="datetime-local" step={60} value={local} onChange={e => setLocal(e.target.value)}/>
          </label>
          <small className="muted">{catalog.error.INVALID_SCHEDULE_TIME}</small>
          <p className="cyan" role="status">{t('抖音创作者中心 · 北京时间 (UTC+8)', 'Douyin Creator Center · Beijing time (UTC+8)')}
            {' · '}{schedule ? beijing.format(new Date(schedule)) : '—'}</p>
        </>}
      </div>
      {unresolvedForSelection && <Toast>{catalog.error.PUBLISH_CONFLICT_UNRESOLVED}</Toast>}
      {error != null && <Toast>{formatError(error)}</Toast>}
      <Button className="primary" disabled={!valid || writing} onClick={submit}><Send/>{submitLabel[mode]}</Button>
    </fieldset>}
    <section className="stack dy-history">
      <h3 className="row"><History/>{t('发布记录', 'Publish history')} · {history.length}</h3>
      {!history.length && <span className="muted">{t('暂无发布记录', 'No submissions yet')}</span>}
      {history.map(item => <HistoryItem key={item.id} item={item}/>)}
    </section>
  </Modal>
}
