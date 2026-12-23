/**
 * Unified Knowledge Feeder — fuses ALL 24 quantitative engines plus up to 16
 * user-uploaded custom CSV/JSON factor columns into a single fixed-width causal
 * Float32Array (`QuantKnowledgePacket`, `48` base features + `0..16` custom = `64` max)
 * with deterministic `featureSchemaHash` lock (`cnb_matrix24_v2`).
 */
import { CausalRingBuffer, MAX_CUSTOM_FACTORS } from '../buffer/CausalRingBuffer';
import { sha256HexSync } from '../buffer/CustomDatasetIngestor';
import { QuantMatrix24 } from './engines';
import { BASE_MATRIX_FEATURE_COUNT, MATRIX_ENGINE_COUNT, QuantKnowledgePacket } from './types';

export const MAX_TOTAL_FEATURES = BASE_MATRIX_FEATURE_COUNT + MAX_CUSTOM_FACTORS; // 64

export function computeFeatureSchemaHash(customFactorNames: string[]): string {
  const schema = `cnb_matrix24_v2|base=${BASE_MATRIX_FEATURE_COUNT}|custom=${customFactorNames.join(',')}`;
  return sha256HexSync(schema).slice(0, 16);
}

function clampFinite(v: number, lim = 6): number {
  if (!Number.isFinite(v)) return 0;
  return v > lim ? lim : v < -lim ? -lim : v;
}

export class QuantKnowledgeFeeder {
  public readonly matrix = new QuantMatrix24();
  private readonly featureBuffer = new Float32Array(MAX_TOTAL_FEATURES);
  private customFactorNames: string[] = [];
  private schemaHash: string;
  private readonly packet: QuantKnowledgePacket;

  constructor(customFactorNames: string[] = []) {
    this.customFactorNames = customFactorNames.slice(0, MAX_CUSTOM_FACTORS);
    this.schemaHash = computeFeatureSchemaHash(this.customFactorNames);
    this.packet = {
      features: this.featureBuffer,
      activeWidth: BASE_MATRIX_FEATURE_COUNT + this.customFactorNames.length,
      featureSchemaHash: this.schemaHash,
      engineCoverage: MATRIX_ENGINE_COUNT,
      snapshot: this.matrix.snapshot,
    };
  }

  public configureCustomFactors(names: string[]): void {
    this.customFactorNames = names.slice(0, MAX_CUSTOM_FACTORS);
    this.schemaHash = computeFeatureSchemaHash(this.customFactorNames);
    this.packet.activeWidth = BASE_MATRIX_FEATURE_COUNT + this.customFactorNames.length;
    this.packet.featureSchemaHash = this.schemaHash;
  }

  public getFeatureSchemaHash(): string {
    return this.schemaHash;
  }

  public getActiveWidth(): number {
    return this.packet.activeWidth;
  }

  public reset(): void {
    this.matrix.reset();
    this.featureBuffer.fill(0);
  }

  /** Step all 24 engines causally and populate the fixed-width pre-allocated Float32Array. */
  public step(
    buf: CausalRingBuffer,
    isCrypto: boolean,
    refRet = 0,
    refClose = 0,
    refSymbol = 'SPY'
  ): QuantKnowledgePacket {
    const s = this.matrix.step(buf, isCrypto, refRet, refClose, refSymbol);
    const f = this.featureBuffer;
    const price = buf.closeAt(0) || 1;

    // 1. Kalman
    f[0] = clampFinite(((s.kalmanLevel - price) / price) * 100);
    f[1] = clampFinite((s.kalmanVelocity / price) * 400);
    f[2] = clampFinite(s.kalmanInnovationZ);
    f[3] = clampFinite(Math.log1p(Math.max(0, s.kalmanSnr)));

    // 2. Gram-Schmidt orthogonalized returns
    f[4] = clampFinite(s.orthoRet1 * 80);
    f[5] = clampFinite(s.orthoRet3 * 50);
    f[6] = clampFinite(s.orthoRet6 * 35);
    f[7] = clampFinite(s.orthoRet12 * 25);

    // 3. OFI & Amihud
    f[8] = clampFinite(s.ofi);
    f[9] = clampFinite(Math.log1p(Math.max(0, s.amihudIlliquidity)));

    // 4. VPIN & Roll spread
    f[10] = clampFinite(s.vpin * 2 - 1);
    f[11] = clampFinite(s.rollEffectiveSpreadBps / 20);

    // 5. K-Means cluster
    f[12] = s.clusterId - 1;
    f[13] = clampFinite(s.vol12 * 100);
    f[14] = clampFinite(s.vol36 * 100);

    // 6. GARCH & Yang-Zhang
    f[15] = clampFinite(s.garchVol * 100);
    f[16] = clampFinite(s.yangZhangVol * 100);

    // 7. Markov / Viterbi HMM
    f[17] = s.pBull * 2 - 1;
    f[18] = s.pChop * 2 - 1;
    f[19] = s.pCrisis * 2 - 1;
    f[20] = clampFinite(s.meanStayBars / 30);

    // 8. Hawkes
    f[21] = clampFinite(s.hawkesIntensity / 2);

    // 9. Jump-Diffusion
    f[22] = clampFinite(s.jumpRatio * 2 - 1);

    // 10. Hurst & OU Half-Life
    f[23] = clampFinite((s.hurstExponent - 0.5) * 4);
    f[24] = clampFinite(Math.log1p(s.ouHalfLifeBars) / 4);

    // 11. Spectral cycle
    f[25] = clampFinite(s.spectralCyclePower * 2 - 1);
    f[26] = clampFinite(Math.sin(s.spectralCyclePhase));

    // 12. Shannon & Permutation entropy
    f[27] = clampFinite(s.shannonEntropy * 2 - 1);
    f[28] = clampFinite(s.permutationEntropy * 2 - 1);

    // 13. Cross-Asset DCC
    f[29] = clampFinite(s.dccCorrelation);
    f[30] = clampFinite(s.crossAssetLeadLagZ);

    // 14. Cointegration spread Z
    f[31] = clampFinite(s.cointegrationSpreadZ);

    // 15. Skewness & excess kurtosis
    f[32] = clampFinite(s.skewness / 2);
    f[33] = clampFinite(s.excessKurtosis / 6);

    // 16. Intraday session & 24/7 crypto cyclical encoding
    f[34] = clampFinite(s.sessionSin, 1);
    f[35] = clampFinite(s.sessionCos, 1);

    // 17. Savitzky-Golay causal quadratic smoother
    f[36] = clampFinite(s.sgSlope * 200);
    f[37] = clampFinite(s.sgBreakoutZ);

    // 18. Kyle's Lambda & square-root execution impact
    f[38] = clampFinite(s.kyleLambda);
    f[39] = clampFinite(s.sqrtImpactBps / 25);

    // 19. HAR-RV realized volatility
    f[40] = clampFinite(s.harRvVol * 100);

    // 20. Bayesian Online Change-Point Detector
    f[41] = clampFinite(s.changePointProb * 2 - 1);
    f[42] = clampFinite(s.runLengthMode / 24);

    // 21. Katz Fractal Roughness Dimension [1.0, 2.0]
    f[43] = clampFinite((s.fractalDimension - 1.5) * 2);

    // 22. Multi-Timeframe (5m / 1h / 1d) Confluence
    f[44] = clampFinite(s.mtfConfluence, 1);
    f[45] = clampFinite(s.mtfTrend1d, 1);

    // 23. Transfer Entropy & Omega Tail Ratio
    f[46] = clampFinite(s.transferEntropy * 2 - 1);
    f[47] = clampFinite(Math.log(Math.max(0.05, s.omegaRatio)));

    // Append custom uploaded factor columns (up to 16)
    const cfCount = this.customFactorNames.length;
    for (let j = 0; j < cfCount; j++) {
      f[BASE_MATRIX_FEATURE_COUNT + j] = clampFinite(buf.customFactorAt(0, j));
    }
    for (let j = cfCount; j < MAX_CUSTOM_FACTORS; j++) {
      f[BASE_MATRIX_FEATURE_COUNT + j] = 0;
    }

    return this.packet;
  }
}
