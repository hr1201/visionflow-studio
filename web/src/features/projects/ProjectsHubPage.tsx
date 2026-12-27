import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Archive, ArchiveRestore, Clapperboard, Copy, MonitorPlay, Plus, Search, Trash2 } from 'lucide-react'
import { useMutation } from '@tanstack/react-query'
import { useStudioStore } from '../../api/sse'
import { api, ApiError } from '../../api/client'
import type { ProjectDTO, ProjectType } from '../../api/types'
import { useI18n } from '../../i18n'
import { Button, EmptyState, Modal, Tabs, Toast } from '../../design/primitives'
import { NewProjectModal } from './NewProjectModal'

type Filter = ProjectType | 'all' | 'archived'
type Action = 'delete'|'duplicate'|'archive'

export function ProjectsHubPage(){
  const {t,locale,formatError,catalog}=useI18n()
  const [filter,setFilter]=useState<Filter>('all')
  const [query,search]=useState('')
  const [creating,create]=useState(false)
  const [dialog,open]=useState<{p:ProjectDTO,action:Action}>()
  const projects=useStudioStore(s=>s.projects)
  const jobs=useStudioStore(s=>s.jobs)
  const newest=new Map<string,typeof jobs[string]>()
  for(const job of Object.values(jobs)){
    const prev=newest.get(job.project_id)
    if(!prev||prev.created_at<job.created_at)newest.set(job.project_id,job)
  }
  const entries=Object.values(projects).filter(p=>
    (filter==='archived'?p.status==='archived':p.status==='active'&&(filter==='all'||filter===p.type))
    && (p.title+' '+p.description).toLowerCase().includes(query.trim().toLowerCase())
  ).sort((a,b)=>b.created_at.localeCompare(a.created_at)||b.id.localeCompare(a.id))
  const mutation=useMutation({
    mutationFn:async(title:string)=>{
      const {p,action}=dialog!
      if(action==='delete')await api.deleteProject(p.id)
      if(action==='duplicate')await api.duplicateProject(p.id,title.trim())
      if(action==='archive')await api.patchProject(p.id,{status:p.status==='active'?'archived':'active'})
    },
    onSuccess:()=>open(undefined)
  })
  const names=(p:ProjectDTO)=>({
    archive:p.status==='active'?t('归档','Archive'):t('恢复项目','Restore'),
    delete:t('删除项目','Delete project'),duplicate:t('复制配置','Duplicate settings')
  })
  const types={cinema:t('电影长片','Cinema'),screen_dub:t('录屏解说','Screen Dub')}
  const details=mutation.error instanceof ApiError?mutation.error.body.details:{}
  return <main className="hub">
    <div className="row between heading">
      <h1>{t('项目空间','Projects')}</h1>
      <Button className="primary" onClick={()=>create(true)}><Plus/>{t('新建项目','New project')}</Button>
    </div>
    <div className="row between toolbar">
      <Tabs<Filter> value={filter} onChange={setFilter} items={[[ 'all',t('全部','All')],['cinema',types.cinema],['screen_dub',types.screen_dub],['archived',t('已归档','Archived')]]}/>
      <label className="search"><Search/><input type="search" aria-label={t('搜索项目','Search projects')} placeholder={t('搜索项目…','Search projects…')} value={query} onChange={e=>search(e.target.value)}/></label>
    </div>
    {!entries.length && (filter==='all'&&!query.trim()?<div className="opening">
      <div className="opening-copy">
        <Clapperboard size={32}/>
        <h2>{t('从第一幕开始','Start your first scene')}</h2>
        <p>{t('创建电影长片，或上传录屏来添加解说与隐私遮罩。','Create a film or upload a screen recording to add narration and privacy masks.')}</p>
        <Button onClick={()=>create(true)}><Plus/>{t('创建首个项目','Create your first project')}</Button>
      </div>
    </div>:<EmptyState>{t('没有匹配的项目','No matching projects')}</EmptyState>)}
    <div className="tiles">
      {entries.map(p=>{
        const latest=newest.get(p.id)
        const Icon=p.type==='cinema'?Clapperboard:MonitorPlay
        return <article className="tile" key={p.id}>
          <Link to={'/projects/'+p.id}>
            <div className={'cover '+p.type}>
              {p.cover_url && <img alt="" src={p.cover_url}/>}
              <span className="badge"><Icon/>{types[p.type]}</span>
              {latest && <div className="meter"><div style={{width:latest.progress+'%'}}/></div>}
            </div>
            <div className="tile-body">
              <h3>{p.title}</h3>
              <div className="row between muted">
                <span>{p.counts.done_jobs} {t('部成片','released')} · {p.counts.running_jobs} {t('进行中','running')}</span>
                {latest && <span>{catalog.jobStatus[latest.status]} · {latest.progress}%</span>}
              </div>
            </div>
          </Link>
          <div className="row tile-foot"><time>{new Date(p.updated_at).toLocaleDateString(locale)}</time>
            {(['duplicate','archive','delete'] as const).map(action=>{
              const Symbol=action==='duplicate'?Copy:action==='delete'?Trash2:p.status==='active'?Archive:ArchiveRestore
              return <Button className="icon" title={names(p)[action]} key={action} onClick={()=>{mutation.reset();open({p,action})}}><Symbol/></Button>
            })}
          </div>
        </article>
      })}
    </div>
    {creating&&<NewProjectModal initial={filter==='screen_dub'?filter:'cinema'} onClose={()=>create(false)}/>}
    {dialog&&<Modal title={names(dialog.p)[dialog.action]} onClose={()=>open(undefined)}>
      <form className="stack" onSubmit={e=>{e.preventDefault();mutation.mutate(String(new FormData(e.currentTarget).get('title')) )}}>
        {dialog.action==='duplicate'?<label>{t('副本名称','Copy title')}<input name="title" required defaultValue={dialog.p.title+t(' 副本',' copy')}/></label>:<h3>{dialog.p.title}</h3>}
        {dialog.action==='delete'&&<p>{t('项目内的任务、分镜和素材也将永久删除。','This permanently removes the jobs, storyboards and assets in this project.')}</p>}
        {mutation.error&&<Toast>{formatError(mutation.error)} {'job_ids' in details && (details.job_ids as string[]).join(', ')}</Toast>}
        <button className={dialog.action==='delete'?'danger':'primary'} disabled={mutation.isPending}>{names(dialog.p)[dialog.action]}</button>
      </form>
    </Modal>}
  </main>
}
