import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, Route, Routes, useParams } from 'react-router-dom'
import { LocaleProvider, useI18n } from '../i18n'
import { useStudioStore } from '../api/sse'
import { AuthGate } from './AuthGate'
import { LayoutShell } from './LayoutShell'
import { ProjectsHubPage } from '../features/projects/ProjectsHubPage'
import { GlobalAssetsPage } from '../features/assets/GlobalAssetsPage'
import { CinemaProjectPage } from '../features/cinema/CinemaProjectPage'
import { DubbingProjectPage } from '../features/dubbing/DubbingProjectPage'
import { EmptyState } from '../design/primitives'

const queryClient = new QueryClient({defaultOptions:{queries:{retry:false,refetchOnWindowFocus:false}}})

function Project() {
  const {id} = useParams()
  const {catalog}=useI18n()
  const project=useStudioStore(s=>s.projects[id!])
  if(!project)return <EmptyState>{catalog.error.PROJECT_NOT_FOUND}</EmptyState>
  const Page=project.type==='cinema'?CinemaProjectPage:DubbingProjectPage
  return <Page key={project.id} project={project}/>
}
export function App(){
  return <LocaleProvider><QueryClientProvider client={queryClient}><BrowserRouter>
    <AuthGate>{(auth,logout)=><LayoutShell logout={auth.auth_required?logout:undefined}>
      <Routes>
        <Route path="/" element={<ProjectsHubPage/>}/>
        <Route path="/assets" element={<GlobalAssetsPage/>}/>
        <Route path="/projects/:id" element={<Project/>}/>
        <Route path="*" element={<ProjectsHubPage/>}/>
      </Routes>
    </LayoutShell>}</AuthGate>
  </BrowserRouter></QueryClientProvider></LocaleProvider>
}
