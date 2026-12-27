import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Activity, ArrowUpRight, ChevronUp, Trash2 } from 'lucide-react'
import { api } from '../../api/client'
import { useStudioStore } from '../../api/sse'
import { useI18n } from '../../i18n'
import { JobMonitor } from './JobMonitor'
import { Modal } from '../../design/primitives'

export function JobDrawer() {
  const { t, catalog, formatError } = useI18n()
  const jobs = useStudioStore(state => state.jobs)
  const projects = useStudioStore(state => state.projects)
  const connected = useStudioStore(state => state.connected)
  const [expanded, setExpanded] = useState(false)
  const drawer = useRef<HTMLElement>(null)
  useEffect(() => {
    if (!drawer.current || typeof ResizeObserver === 'undefined') return
    const style = document.documentElement.style
    const observer = new ResizeObserver(([entry]) => {
      style.setProperty('--drawer-height', entry.target.getBoundingClientRect().height + 'px')
    })
    observer.observe(drawer.current)
    return () => {
      observer.disconnect()
      style.removeProperty('--drawer-height')
    }
  }, [])
  const [selected, setSelected] = useState('')
  const [removing, setRemoving] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  const sorted = Object.values(jobs).sort((a, b) => b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id))
  const running = sorted.filter(j => ['queued', 'scripting', 'imaging', 'videoing', 'rendering'].includes(j.status))
  const current = jobs[selected] ?? running[0] ?? sorted[0]

  async function remove() {
    setBusy(true)
    try {
      await api.deleteJob(removing)
      setRemoving('')
    } catch (e) {
      setError(e)
    } finally {
      setBusy(false)
    }
  }
  return <aside ref={drawer} className="vf-drawer" onKeyDown={e => {
    if (e.key === 'Escape' && !removing) setExpanded(false)
  }}>
    <button type="button" className="vf-drawer-toggle" aria-expanded={expanded} aria-controls="jobs-panel" onClick={() => {
      if (!expanded && current) setSelected(current.id)
      setExpanded(!expanded)
    }}>
      <Activity size={16} className="cyan" />{t('任务队列', 'Job queue')}
      <span className="badge">{running.length} {t('运行中', 'running')}</span>
      {running.length > 0 && <span className="vf-drawer-running">{running[0].title} · {running[0].progress}%</span>}
      <span className={connected ? 'vf-online' : 'amber'}>{connected ? t('已连接', 'Live') : t('重连中', 'Reconnecting')}</span>
      <ChevronUp size={16} />
    </button>
    {expanded && <div id="jobs-panel" className="vf-drawer-content">
      {!current ? <p className="muted">{t('还没有任务', 'No jobs yet')}</p> : <>
        <div className="vf-drawer-list">
          {sorted.map(job => <button type="button" key={job.id} aria-pressed={current.id === job.id} onClick={() => setSelected(job.id)}>
            <span>{projects[job.project_id]?.title} · {job.title}</span>
            <small data-status={job.status}>{catalog.jobStatus[job.status]} · {job.progress}%</small>
          </button>)}
        </div>
        <div className="vf-drawer-details">
          <JobMonitor key={current.id} job={current} />
          <div className="row">
            <Link to={'/projects/' + encodeURIComponent(current.project_id) + '?job=' + encodeURIComponent(current.id)} onClick={() => setExpanded(false)}>
              {t('前往项目', 'Open project')} <ArrowUpRight size={14} />
            </Link>
            <button type="button" className="icon" title={t('删除任务', 'Delete job')} disabled={running.includes(current)} onClick={() => {
              setRemoving(current.id)
              setError(undefined)
            }}><Trash2 size={15} /></button>
          </div>
        </div>
      </>}
    </div>}
    {jobs[removing] && <Modal title={t('删除任务', 'Delete job')} onClose={() => !busy && setRemoving('')}>
      <div className="stack">
        <strong>{jobs[removing].title}</strong>
        <p>{t('删除后无法撤销。', 'This cannot be undone.')}</p>
        {error != null && <p role="alert">{formatError(error)}</p>}
        <button type="button" className="danger" onClick={remove} disabled={busy}>{t('确认删除', 'Confirm deletion')}</button>
      </div>
    </Modal>}
  </aside>
}

