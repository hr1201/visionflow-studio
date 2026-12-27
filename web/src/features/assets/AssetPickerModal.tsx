import type {ProjectDTO,AssetDTO} from '../../api/types'
import {Modal} from '../../design/primitives'
import {useI18n} from '../../i18n'
import {AssetLibrary} from './GlobalAssetsPage'

export function AssetPickerModal({project,role,onClose,onSelect}:{
  project:ProjectDTO,role:'character'|'scene',onClose:()=>void,onSelect:(asset:AssetDTO)=>void
}){
  const {t}=useI18n()
  const roleLabel = role==='character' ? t('角色参考图','Character reference') : t('场景参考图','Scene reference')
  return <Modal title={t('选择','Choose')+' · '+roleLabel} onClose={onClose}>
    <AssetLibrary project={project} role={role} onSelect={a=>{onSelect(a);onClose()}}/>
  </Modal>
}
