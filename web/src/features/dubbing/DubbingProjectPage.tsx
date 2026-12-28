import { useEffect, useRef, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { Edit3, Film, Mic2, ScanEye, ShieldCheck, UploadCloud } from 'lucide-react'
import { api } from '../../api/client'
import { useStudioStore } from '../../api/sse'
import type { JobPublicDTO, ProjectDTO } from '../../api/types'
import { MediaPlayer } from '../../components/MediaPlayer'
import { EmptyState, Studio } from '../../design/primitives'
import { useI18n } from '../../i18n'
import { JobMonitor } from '../jobs/JobMonitor'
import { DouyinPublishAction } from '../publish/DouyinPublishModal'
import { NarrationOptions, ReviewWorkbench, type Narration } from './ReviewWorkbench'
import './dubbing.css'

function ChunkUploader({ project, onUploaded, onBusy }: {
  project: ProjectDTO, onUploaded: (jobId: string) => void, onBusy: (busy: boolean) => void
}) {
  const { t, formatError } = useI18n()
  const [file, setFile] = useState<File>()
  const [progress, setProgress] = useState(0)
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  const input = useRef<HTMLInputElement>(null)
  const [meta, setMeta] = useState<Narration>({
    voice: project.default_settings.voice, locale: project.default_settings.locale,
    context: project.description, show_hud: true,
  })
  function select(next?: File) {
    if (busy || !next) return
    setError(undefined)
    setFile(next)
    setProgress(0)
  }
  async function upload() {
    if (!file || busy) return
    setBusy(true)
    onBusy(true)
    setError(undefined)
    try {
      const result = await api.upload(project.id, file, meta, setProgress)
      onUploaded(result.job_ids[0])
    } catch (e) {
      setError(e)
    } finally {
      onBusy(false)
      setBusy(false)
    }
  }
  return <fieldset className="stack dub-fieldset" disabled={busy || project.status === 'archived'}>
    <input type="file" ref={input} accept="video/*,.mkv" hidden onChange={e => {
      select(e.target.files?.[0])
      e.target.value = ''
    }} />
    <button type="button" className="dub-drop" data-dragging={dragging}
      onClick={() => input.current?.click()}
      onDragOver={e => { e.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)}
      onDrop={e => { e.preventDefault(); setDragging(false); select(e.dataTransfer.files[0]) }}>
      <UploadCloud />
      <strong>{file?.name ?? t('拖入录屏或点击选择文件', 'Drop a recording or choose a file')}</strong>
      <span className="muted">{file && (file.size / 1048576).toFixed(1) + ' MiB · '}{t('按 3 MiB 顺序上传', 'Sequential 3 MiB uploads')}</span>
    </button>
    {(busy || progress > 0) && <div className="dub-progress">
      <progress aria-label={t('上传进度', 'Upload progress')} max={1} value={progress} />
      <span>{Math.round(progress * 100)}%</span>
    </div>}
    <NarrationOptions value={meta} onChange={patch => { setMeta({ ...meta, ...patch }); setProgress(0) }} />
    {error != null && <p role="alert">{formatError(error)}</p>}
    <button type="button" className="primary" disabled={!file?.size || !meta.voice.trim()} onClick={upload}>
      <ScanEye />{busy ? t('正在上传', 'Uploading') : t('上传并分析录屏', 'Upload & analyze')}
    </button>
  </fieldset>
}

function reviewable(job: JobPublicDTO) {
  return job.dub_plan && (job.status === 'awaiting_review' || job.status === 'done')
}

export function DubbingProjectPage({ project }: { project: ProjectDTO }) {
  const { t, catalog } = useI18n()
  const { search, key } = useLocation()
  const requested = new URLSearchParams(search).get('job')
  const jobs = useStudioStore(s => s.jobs)
  const projectJobs = Object.values(jobs).filter(j => j.project_id === project.id && j.operation === 'screen_dub')
    .sort((a, b) => b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id))
  const [stage, setStage] = useState(requested ? 2 : 0)
  const [selection, setSelection] = useState(requested ?? '')
  const [busy, setBusy] = useState(false)
  const [dirty, setDirty] = useState(false)
  const stages = [t('上传录屏', 'Upload recording'), t('隐私与口播', 'Privacy & narration'), t('压制监控', 'Render monitor'), t('成品与再编辑', 'Releases & re-edit')]
  const options = projectJobs.filter(j => stage === 3 ? j.media_url : stage === 1 ? reviewable(j) : true)
  const job = selection ? projectJobs.find(j => j.id === selection) : options[0]
  const archived = project.status === 'archived'

  useEffect(() => {
    if (requested) {
      setSelection(requested)
      setStage(2)
      setDirty(false)
    }
  }, [key, requested])

  useEffect(() => {
    if (!selection && job && stage > 0) setSelection(job.id)
  }, [selection, job, stage])

  useEffect(() => {
    if (job?.status === 'failed' && job.resume_mode === 'reanalyze' && job.dub_plan === null) {
      setDirty(false)
    }
  }, [job])

  useEffect(() => {
    if (!dirty && !busy) return
    function warn(e: BeforeUnloadEvent) { e.preventDefault(); e.returnValue = true }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty, busy])

  function go(next: number, id = job?.id) {
    if (busy || (dirty && !window.confirm(t('放弃未保存的修改？', 'Discard unsaved changes?')))) return
    const choices = projectJobs.filter(item => next === 1 ? reviewable(item) : next === 3 ? item.media_url : true)
    setDirty(false)
    setSelection(choices.find(item => item.id === id)?.id ?? choices[0]?.id ?? '')
    setStage(next)
  }
  const inspector = <div className="stack">
    <h3 className="row"><Mic2 size={16} />{t('录屏解说', 'Screen dub')}</h3>
    {stage === 0 ? <>
      <p className="muted">{t('画面分析会使用配置的模型服务。请确认有权将未打码的录屏内容发送给服务商。', 'Analysis uses your configured model service. Check permission to send unredacted recording content before uploading.')}</p>
      <div className="row"><ShieldCheck size={16} />{t('隐私审查', 'Privacy review')}</div>
      <p className="muted">{t('分析完成后手动核对敏感区域与步骤口播，再开始压制。', 'After analysis, verify sensitive areas and narration before rendering.')}</p>
    </> : job && <>
      <strong>{job.title}</strong>
      <small className="muted">{job.id} · v{job.state_revision}</small>
      <span>{catalog.jobStatus[job.status]} · {job.progress}%</span>
      {job.dub_plan && <dl className="dub-summary">
        <dt>{t('原片时长', 'Source length')}</dt><dd>{job.dub_plan.source_duration_sec.toFixed(2)} s</dd>
        <dt>{t('隐私项', 'Privacy items')}</dt><dd>{job.dub_plan.privacy_items.length}</dd>
        <dt>{t('剪除区间', 'Manual cuts')}</dt><dd>{job.dub_plan.cuts.length}</dd>
        <dt>{t('口播步骤', 'Steps')}</dt><dd>{job.dub_plan.steps.length}</dd>
      </dl>}
      {job.media_url && stage !== 3 && <button disabled={busy} onClick={() => go(3)}><Film />{t('查看成品', 'View release')}</button>}
    </>}
    {busy && <p role="status">{t('处理中，请保持页面打开。', 'Working. Keep this page open.')}</p>}
  </div>

  return <Studio project={project} stages={stages} stage={stage} onStage={next => next !== stage && go(next)} inspector={inspector}>
    <section className="panel stack dub-studio">
      <div className="row between">
        <h2>{stages[stage]}</h2>
        {stage !== 0 && options.length > 0 && <select disabled={busy} aria-label={t('选择任务', 'Select job')}
          value={job?.id ?? ''} onChange={e => go(stage, e.target.value)}>
          {!options.some(item => item.id === job?.id) && <option value={job?.id ?? ''}>{t('选择任务', 'Select job')}</option>}
          {options.map(item => <option key={item.id} value={item.id}>{item.title} · {item.id}</option>)}
        </select>}
      </div>
      {archived && <p className="amber">{catalog.error.PROJECT_ARCHIVED}</p>}
      {stage === 0 ? <ChunkUploader project={project} onBusy={setBusy} onUploaded={id => {
        setSelection(id)
        setStage(2)
      }} /> : !job ? <EmptyState>{stage === 3 ? t('暂无成品', 'No releases yet') : stage === 1
        ? t('暂无可审查的录屏', 'No recordings ready for review') : t('等待任务数据', 'Waiting for a job')}</EmptyState>
      : stage === 1 ? reviewable(job)
        ? <ReviewWorkbench key={job.id} job={job} onBusy={setBusy} onDirty={setDirty} onRender={() => setStage(2)} archived={archived} />
        : job.status === 'failed' && job.resume_mode === 'reanalyze'
          ? <EmptyState>
              <div className="stack">
                <p>{job.error_code ? catalog.error[job.error_code] ?? catalog.error.PRIVACY_SCAN_FAILED : catalog.error.PRIVACY_SCAN_FAILED}</p>
                <button type="button" className="primary" onClick={() => { setDirty(false); setStage(2) }}>
                  <ScanEye />{t('前往压制监控并重新分析', 'Open monitor to reanalyze')}
                </button>
              </div>
            </EmptyState>
          : <EmptyState>{catalog.error.REVIEW_NOT_ALLOWED}</EmptyState>
      : stage === 2 ? <>
        <JobMonitor key={job.id} job={job} />
        {job.status === 'awaiting_review' && job.dub_plan && <button className="primary" onClick={() => go(1)}>
          <ScanEye />{t('开始审查', 'Review recording')}</button>}
        {job.media_url && <button className="primary" onClick={() => go(3)}><Film />{t('回放成品', 'Play release')}</button>}
      </> : job.media_url && <>
        <MediaPlayer key={job.id} job={job} actions={displayed =>
          <DouyinPublishAction displayed={displayed} archived={archived}/>}/>
        {reviewable(job) && <button onClick={() => go(1)}><Edit3 />{t('重新编辑', 'Re-edit')}</button>}
      </>}
    </section>
  </Studio>
}

