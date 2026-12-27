import { useEffect, useId, useRef, useState, type ComponentProps, type ReactNode } from 'react'
import { ChevronLeft, PanelLeft, SlidersHorizontal, X } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useI18n } from '../i18n'
import type { ProjectDTO } from '../api/types'

export function Button({className='', ...props}: ComponentProps<'button'>) {
  return <button type="button" className={className} {...props}/>
}
export function Badge({children}: {children: ReactNode}) {
  return <span className="badge">{children}</span>
}
export function Card({className='', ...props}: ComponentProps<'article'>) {
  return <article className={'panel '+className} {...props}/>
}
export function EmptyState({children}: {children: ReactNode}) {
  return <div className="empty">{children}</div>
}
export function Toast({children}: {children: ReactNode}) {
  return children ? <div className="notice" role="alert">{children}</div> : null
}
export function Tabs<T extends string>({items,value,onChange}: {
  items: [T,string][], value:T, onChange:(value:T)=>void
}) {
  return <div className="filters">{items.map(([key,label])=>
    <button type="button" key={key} aria-pressed={key===value} onClick={()=>onChange(key)}>{label}</button>
  )}</div>
}

export function Modal({title,onClose,children}: {title:string,onClose:()=>void,children:ReactNode}) {
  const {t} = useI18n()
  const id = useId()
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(()=>{
    const element = ref.current!
    if(element.showModal) element.showModal()
    else element.open = true
    return ()=>element.close?.()
  },[])
  return <dialog ref={ref} aria-labelledby={id} onCancel={e=>{e.preventDefault();onClose()}}
    onClick={e=>{if(e.target===e.currentTarget)onClose()}}>
    <div className="modal-body stack">
      <div className="row between">
        <h2 id={id}>{title}</h2>
        <Button className="icon" aria-label={t('关闭','Close')} onClick={onClose}><X/></Button>
      </div>
      {children}
    </div>
  </dialog>
}

interface StudioProps {
  project: ProjectDTO
  stages: string[]
  stage: number
  onStage: (stage:number)=>void
  children: ReactNode
  inspector: ReactNode
}
export function Studio({project,stages,stage,onStage,children,inspector}: StudioProps) {
  const {t}=useI18n()
  const [drawer,open]=useState<'left'|'right'|null>(null)
  useEffect(()=>{
    if(!drawer)return
    function escape(e:KeyboardEvent){if(e.key==='Escape') open(null)}
    window.addEventListener('keydown',escape)
    return ()=>window.removeEventListener('keydown',escape)
  },[drawer])
  const controls = t('属性','Inspector')
  return <div className="studio">
    <div className="studio-mobile between">
      <Button onClick={()=>open('left')}><PanelLeft/>{stages[stage]}</Button>
      <Button onClick={()=>open('right')}><SlidersHorizontal/>{controls}</Button>
    </div>
    {drawer && <button className="scrim" aria-label={t('收起','Dismiss')} onClick={()=>open(null)}/>}
    <aside className={'rail '+(drawer==='left'?'shown':'')}>
      <Link className="row muted" to="/"><ChevronLeft/>{t('项目空间','Projects')}</Link>
      <h2>{project.title}</h2>
      <nav>{stages.map((label,i)=><Button key={i} aria-current={stage===i?'step':undefined} onClick={()=>{onStage(i);open(null)}}>
        <span>{String(i+1).padStart(2,'0')}</span>{label}
      </Button>)}</nav>
    </aside>
    <main className="work">{children}</main>
    <aside className={'inspector '+(drawer==='right'?'shown':'')}>
      <Button className="studio-mobile" onClick={()=>open(null)}><X/>{controls}</Button>
      {inspector}
    </aside>
  </div>
}
