import { PageHead, SIM_NOTE } from '../components/ui'
import { CommandCenter } from './lab/CommandCenter'
import { PartitionMap } from './lab/PartitionMap'
import { Pipeline } from './lab/Pipeline'
import { OracleViz } from './lab/OracleViz'
import { RoundTimeline } from './lab/RoundTimeline'
import { BatchCards } from './lab/BatchCards'
import { LearningCurves } from './lab/LearningCurves'
import { RoundDetails } from './lab/RoundDetails'

export function ActiveLearningLab() {
  return (
    <div className="page">
      <PageHead title="Active Learning Lab" sub={SIM_NOTE} />
      <CommandCenter />
      <div className="lab-row lab-top"><Pipeline /><PartitionMap /></div>
      <RoundTimeline />
      <div className="lab-row lab-mid"><BatchCards /><OracleViz /></div>
      <div className="lab-row lab-bottom"><LearningCurves /><RoundDetails /></div>
    </div>
  )
}
