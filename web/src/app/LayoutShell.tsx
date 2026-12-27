import {useEffect, useState, type ReactNode} from 'react'
import {NavLink} from 'react-router-dom'
import {FolderKanban, Images, LogOut, Settings2} from 'lucide-react'
import {subscribe,useStudioStore} from '../api/sse'
import {useI18n} from '../i18n'
import {Button,EmptyState} from '../design/primitives'
import {LocaleSwitcher} from './AuthGate'
import {JobDrawer} from '../features/jobs/JobDrawer'
import {SettingsModal} from '../features/settings/SettingsModal'

function Health(){
  const {catalog,t}=useI18n()
  const status=useStudioStore(s=>s.provider_status)
  return <div className="health">{(['gemini','video','llm'] as const).map(k=>{
    const state=status?.[k].status??'unknown'
    const name=k==='video'?t('视频引擎','Video'):k==='gemini'?'Gemini':'LLM'
    return <span key={k} title={name+' · '+catalog.providerStatus[state]}>
      <i data-state={state}/>{name} <small>{catalog.providerStatus[state]}</small>
    </span>
  })}</div>
}

export function LayoutShell({children,logout}:{children:ReactNode,logout?:()=>void}){
  const {t}=useI18n()
  const [settings,show]=useState(false)
  const ready=useStudioStore(s=>s.ready)
  const connected=useStudioStore(s=>s.connected)
  useEffect(()=>{
    const stop=subscribe()
    return ()=>{stop();useStudioStore.getState().reset()}
  },[])
  return <>
    <header className="topbar">
      <div className="brand"><img src="/mark.svg" alt="" width="32"/>VisionFlow <span>Studio</span></div>
      <nav>
        <NavLink to="/"><FolderKanban/>{t('项目空间','Projects')}</NavLink>
        <NavLink to="/assets"><Images/>{t('全局资产库','Assets')}</NavLink>
      </nav>
      <Health/>
      <LocaleSwitcher/>
      <Button className="icon" aria-label={t('设置','Settings')} onClick={()=>show(true)}><Settings2/></Button>
      {logout && <Button className="icon" aria-label={t('退出登录','Log out')} onClick={logout}><LogOut/></Button>}
    </header>
    {ready&&!connected && <p role="status" className="disconnect">{t('连接已中断，正在重新同步…','Disconnected. Reconnecting…')}</p>}
    {ready?children:<EmptyState>{t('正在同步工作室…','Syncing studio…')}</EmptyState>}
    {settings && <SettingsModal onClose={()=>show(false)}/>}
    <JobDrawer/>
  </>
}
