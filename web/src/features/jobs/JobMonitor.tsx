import { useState } from 'react'
import { AlertTriangle, Aperture, AudioLines, CheckCircle2, Clapperboard, Eye, FilePenLine, Film, Image, LockKeyhole, RefreshCw, Scan, ShieldCheck, Upload } from 'lucide-react'
import type { JobPublicDTO, JobStepDTO, NodeCode, ResumeRequest } from '../../api/types'
import { api } from '../../api/client'
import { Modal } from '../../design/primitives'
import { useI18n } from '../../i18n'
import './jobs.css'

const icons = {
  plan: Clapperboard, script: FilePenLine, images: Image, video: Aperture, audio: AudioLines,
  render: Film, upload: Upload, analyze: Scan, review: Eye,
}

type Recovery = Omit<ResumeRequest, 'request_id'> & { id: string }

export function ResumeButton({ job }: { job: JobPublicDTO }) {
  const { t, catalog, formatError } = useI18n()
  const [intent, setIntent] = useState<Recovery>()
  const [accepted, setAccepted] = useState<Recovery>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  const { id, resume_mode, state_revision } = job
  if (!job.can_resume || !resume_mode) {
    return job.status === 'failed' ? <span className="badge"><LockKeyhole size={13} />{t('恢复已锁定', 'Recovery locked')}</span> : null
  }
  if (accepted?.id === id && accepted.expected_state_revision === state_revision) {
    return <span className="badge"><CheckCircle2 size={14} />{t('已提交恢复', 'Recovery accepted')}</span>
  }
  const current = intent?.id === id && intent.expected_resume_mode === resume_mode && intent.expected_state_revision === state_revision
  async function submit() {
    if (!current || busy) return
    setBusy(true)
    setError(undefined)
    try {
      const { expected_state_revision, expected_resume_mode } = intent
      await api.resume(id, { expected_state_revision, expected_resume_mode })
      setAccepted(intent)
      setIntent(undefined)
    } catch (e) {
      setError(e)
    } finally {
      setBusy(false)
    }
  }
  return <>
    <button type="button" onClick={() => {
      setError(undefined)
      setIntent({ id, expected_resume_mode: resume_mode, expected_state_revision: state_revision })
    }}><RefreshCw size={14} />{t('恢复', 'Resume')} · {catalog.resume[resume_mode]}</button>
    {intent && intent.id === id && <Modal title={t('确认恢复范围', 'Review recovery scope')} onClose={() => !busy && setIntent(undefined)}>
      <div className="stack">
        <strong>{job.title}</strong>
        <div>{catalog.resume[intent.expected_resume_mode]} · v{intent.expected_state_revision}</div>
        {intent.expected_resume_mode === 'generate_remaining'
          ? <p className="amber"><AlertTriangle size={16} /> {t('仅生成尚未提交的幕次，可能产生新的视频费用。', 'Generate only previously unsubmitted reels. This may incur new video charges.')}</p>
          : <p className="cyan"><ShieldCheck size={16} /> {t('此操作不会发起新的视频生成请求。', 'This action sends no new video generation requests.')}</p>}
        {!current && <p role="alert">{t('状态已变化，请关闭后重新核对。', 'State changed. Close and review the new recovery options.')}</p>}
        {error != null && <p role="alert">{formatError(error)}</p>}
        <button type="button" className="primary" onClick={submit} disabled={!current || busy}>{t('确认恢复', 'Confirm recovery')}</button>
      </div>
    </Modal>}
  </>
}

export function JobMonitor({ job, onNode }: { job: JobPublicDTO, onNode?: (node: NodeCode) => void }) {
  const { t, catalog, formatStage, formatStepDetail } = useI18n()
  const [selected, setSelected] = useState<{ id: string, node: NodeCode }>()
  const node = selected?.id === job.id ? selected.node : job.active_node
  const active = job.steps.find(step => step.node === node)
  function inspect(step: JobStepDTO) {
    setSelected({ id: job.id, node: step.node })
    onNode?.(step.node)
  }
  return <section className="vf-monitor stack" aria-label={job.title}>
    <div className="vf-monitor-top">
      <span className="badge" data-status={job.status}>{catalog.jobStatus[job.status]}</span>
      <strong>{job.title}</strong><span className="cyan">{job.progress}%</span>
    </div>
    <progress aria-label={job.title} value={job.progress} max={100} />
    <div role="status">{formatStage(job)}</div>
    <div className="vf-nodes">
      {job.steps.map(step => {
        const Icon = icons[step.node]
        return <button type="button" key={step.node} aria-pressed={step.node === node} title={formatStepDetail(step)}
          data-status={step.status} onClick={() => inspect(step)}>
          <Icon size={18} />
          <span>{catalog.node[step.node]}</span>
          <small>{step.status === 'skipped' ? catalog.step.SKIPPED : step.progress + '%'}</small>
        </button>
      })}
    </div>
    {active && <p className="muted">{catalog.node[active.node]} · {formatStepDetail(active)}</p>}
    {job.error_code && <p role="alert">{catalog.error[job.error_code] || job.error || job.error_code} · {job.error_code}</p>}
    <div className="row">
      {job.has_cloud_checkpoint && <span className="badge"><ShieldCheck size={14} />{t('已保留云端记录', 'Cloud checkpoint retained')}</span>}
      <ResumeButton key={job.id} job={job} />
    </div>
  </section>
}

