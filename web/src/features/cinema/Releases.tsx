import { useState, useEffect } from 'react'
import { CornerDownRight, Film, Plus } from 'lucide-react'
import type { JobPublicDTO } from '../../api/types'
import { useI18n } from '../../i18n'
import { EmptyState } from '../../design/primitives'
import { MediaPlayer } from '../../components/MediaPlayer'
import { DouyinPublishAction } from '../publish/DouyinPublishModal'

interface Props {
  jobs: JobPublicDTO[]
  initialId?: string
  archived: boolean
  onSelect: (id: string) => void
  onSequel: (parent: JobPublicDTO) => void
}

export function Releases({jobs, initialId, archived, onSelect, onSequel}:Props) {
  const {t} = useI18n()
  const movies = jobs.filter(j => j.media_url)
  // Keep the original selection as SSE adds newly completed releases.
  const [selected,setSelected] = useState(initialId ?? movies[0]?.id)
  const chosen = movies.find(j => j.id === selected) ?? movies[0]
  useEffect(() => { if(chosen) onSelect(chosen.id) }, [chosen?.id, onSelect])
  if (!movies.length) return <EmptyState>{t('成片发布后会显示在这里。','Published films appear here.')}</EmptyState>
  const movie = chosen
  if (movie.id !== selected) setSelected(movie.id)
  const ids = new Set(movies.map(j => j.id))
  const children = new Map<string|null,JobPublicDTO[]>()
  for (const job of movies) {
    const key = job.parent_job_id && ids.has(job.parent_job_id) ? job.parent_job_id : null
    const bucket = children.get(key) ?? []
    bucket.push(job)
    children.set(key,bucket)
  }
  function branch(parent:string|null, depth:number):React.ReactNode {
    return children.get(parent)?.map(job => <li key={job.id}>
      <button aria-pressed={job.id===movie.id} onClick={()=>{setSelected(job.id);onSelect(job.id)}}>
        {job.parent_job_id ? <CornerDownRight size={15}/> : <Film size={15}/>}
        {job.parent_title && !parent && <span className="muted">{job.parent_title} → </span>}
        <strong>{job.title}</strong>
        <small className="muted">v{job.media_revision} · {job.actual_duration?.toFixed(1)}s</small>
      </button>
      {children.has(job.id) && <ul style={{paddingLeft:depth<5?'1rem':0}}>{branch(job.id,depth+1)}</ul>}
    </li>)
  }
  return <div className="stack">
    <h2>{movie.title}</h2>
    <MediaPlayer job={movie} actions={displayed => <>
      {movie.can_extend && displayed.media_revision===movie.media_revision && !archived &&
        <button className="primary" onClick={()=>onSequel(movie)}><Plus size={15}/>{t('续拍下一幕','Shoot a sequel')}</button>}
      <DouyinPublishAction displayed={displayed} archived={archived}/>
    </>}/>
    <h3>{t('续拍血缘','Film lineage')}</h3>
    <ul className="vf-lineage">{branch(null,0)}</ul>
  </div>
}
