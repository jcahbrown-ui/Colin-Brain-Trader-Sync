/**
 * PortableExporter — Standalone user-requested exporter emitting schema-locked
 * quantized Int8 / Float16 `ttsky_transfer.json`-compatible model bundles.
 * Completely decoupled from any external desk, wallet, or live execution endpoint.
 */
import { ColinMlpEngine } from '../neural/ColinMlpEngine';
import { FactoryBrainRecord, formatCanonicalBrainName } from './BrainLifecycleStore';

export interface StandaloneExportBundle {
  format: 'cnb-standalone-brain-v1';
  canonicalName: string;
  brainIndex: number;
  level: number;
  lineageHash: string;
  featureSchemaHash: string;
  customFactorNames: string[];
  engineCoverage: number;
  quantization: 'i8' | 'f16';
  verified: boolean;
  metrics: FactoryBrainRecord['metrics'];
  drift: FactoryBrainRecord['drift'];
  portableModel: {
    kind: 'mlp';
    layers: ReturnType<ColinMlpEngine['exportQuantizedLayers']>;
  };
  metaLabeler: FactoryBrainRecord['metaState'];
  exportedAt: string;
}

export function exportStandaloneBrainBundle(
  brain: FactoryBrainRecord,
  quantization: 'i8' | 'f16' = 'i8'
): StandaloneExportBundle {
  const mlp = ColinMlpEngine.deserialize(brain.mlpState);
  return {
    format: 'cnb-standalone-brain-v1',
    canonicalName: formatCanonicalBrainName(brain.brainIndex, brain.xp.level),
    brainIndex: brain.brainIndex,
    level: brain.xp.level,
    lineageHash: brain.lineageHash,
    featureSchemaHash: brain.featureSchemaHash,
    customFactorNames: brain.customFactorNames,
    engineCoverage: brain.engineCoverage,
    quantization,
    verified: brain.metrics.verified,
    metrics: brain.metrics,
    drift: brain.drift,
    portableModel: {
      kind: 'mlp',
      layers: mlp.exportQuantizedLayers(quantization),
    },
    metaLabeler: brain.metaState,
    exportedAt: new Date().toISOString(),
  };
}

export function downloadStandaloneBrainJson(
  brain: FactoryBrainRecord,
  quantization: 'i8' | 'f16' = 'i8'
): void {
  const bundle = exportStandaloneBrainBundle(brain, quantization);
  const blob = new Blob([JSON.stringify(bundle, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `colin_brain_${brain.brainIndex}_lv${brain.xp.level}_${quantization}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
