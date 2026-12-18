import { Navigate, Route, Routes } from 'react-router-dom'
import { AppProvider } from './state/app'
import { SimProvider } from './state/sim'
import { Shell } from './layout/Shell'
import { Hero } from './pages/Hero'
import { Overview } from './pages/Overview'
import { PredictionExplorer } from './pages/PredictionExplorer'
import { ActiveLearningLab } from './pages/ActiveLearningLab'
import { UncertaintyAnalysis } from './pages/UncertaintyAnalysis'
import { Evaluation } from './pages/Evaluation'

export function App() {
  return (
    <AppProvider>
      <SimProvider>
        <Routes>
          <Route path="/" element={<Hero />} />
          <Route path="/app" element={<Shell />}>
            <Route index element={<Navigate to="overview" replace />} />
            <Route path="overview" element={<Overview />} />
            <Route path="predict" element={<PredictionExplorer />} />
            <Route path="lab" element={<ActiveLearningLab />} />
            <Route path="uncertainty" element={<UncertaintyAnalysis />} />
            <Route path="evaluation" element={<Evaluation />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </SimProvider>
    </AppProvider>
  )
}
