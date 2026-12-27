import { useState } from 'react'
import { Clapperboard, MonitorPlay, ArrowRight } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { useMutation } from '@tanstack/react-query'
import { api } from '../../api/client'
import type { ProjectType } from '../../api/types'
import { useI18n } from '../../i18n'
import { Button, Modal, Toast } from '../../design/primitives'

export function NewProjectModal({onClose,initial}:{onClose:()=>void, initial:ProjectType}){
  const {t,locale,formatError}=useI18n()
  const [type,choose]=useState(initial)
  const navigate=useNavigate()
  const create=useMutation({
    mutationFn:(data:FormData)=>api.createProject({type,title:String(data.get('title')).trim(),
      description:String(data.get('description')).trim(),
      default_settings:{locale,voice:locale==='en-US'?'en-US-JennyNeural':'zh-CN-XiaoxiaoNeural'}}),
    onSuccess:project=>navigate('/projects/'+project.id)
  })
  return <Modal title={t('新建项目','New project')} onClose={onClose}>
    <form className="stack" onSubmit={e=>{e.preventDefault();create.mutate(new FormData(e.currentTarget))}}>
      <div className="grid2 choice">
        <Button aria-pressed={type==='cinema'} onClick={()=>choose('cinema')}><Clapperboard/>{t('电影长片','Cinema')}
          <small>{t('编排分镜并拍摄原生音画影片','Plan reels and shoot with native audio')}</small></Button>
        <Button aria-pressed={type==='screen_dub'} onClick={()=>choose('screen_dub')}><MonitorPlay/>{t('录屏解说','Screen Dub')}
          <small>{t('审查隐私并添加分步解说','Mask sensitive details and add narration')}</small></Button>
      </div>
      <label>{t('项目名称','Project title')}<input name="title" required pattern=".*\S.*" autoFocus/></label>
      <label>{t('项目简介（选填）','Description (optional)')}<textarea name="description" rows={3}/></label>
      {create.error && <Toast>{formatError(create.error)}</Toast>}
      <button className="primary" disabled={create.isPending}>{t('创建并打开','Create and open')}<ArrowRight/></button>
    </form>
  </Modal>
}
