import React from 'react';

interface CnbLogoProps {
  size?: number;
  className?: string;
}

/**
 * Custom inline SVG mark depicting an industrial neural factory
 * producing glowing brains along an assembly pipeline.
 */
export const CnbLogo: React.FC<CnbLogoProps> = ({ size = 36, className = '' }) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Colin Network Brainstorm factory logo"
      role="img"
    >
      <defs>
        <linearGradient id="cnb-frame" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0f172a" />
          <stop offset="100%" stopColor="#020617" />
        </linearGradient>
        <linearGradient id="cnb-glow" x1="12" y1="20" x2="52" y2="44" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#34d399" />
          <stop offset="55%" stopColor="#22d3ee" />
          <stop offset="100%" stopColor="#818cf8" />
        </linearGradient>
        <radialGradient id="cnb-node" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#a7f3d0" />
          <stop offset="65%" stopColor="#10b981" />
          <stop offset="100%" stopColor="#064e3b" stopOpacity="0" />
        </radialGradient>
      </defs>

      {/* Chassis */}
      <rect x="2" y="2" width="60" height="60" rx="14" fill="url(#cnb-frame)" stroke="#334155" strokeWidth="2" />

      {/* Factory roof & smokestacks */}
      <path d="M10 26L20 18V25L30 18V25L40 18V26" stroke="#64748b" strokeWidth="2" strokeLinejoin="round" />
      <rect x="44" y="10" width="5" height="16" rx="1.5" fill="#1e293b" stroke="#64748b" strokeWidth="1.5" />
      <rect x="51" y="14" width="4" height="12" rx="1" fill="#1e293b" stroke="#64748b" strokeWidth="1.5" />
      <circle cx="46.5" cy="7.5" r="1.5" fill="#34d399" opacity="0.8" />
      <circle cx="53" cy="11" r="1.2" fill="#22d3ee" opacity="0.7" />

      {/* Overhead gantry crane arm */}
      <line x1="12" y1="26" x2="52" y2="26" stroke="#475569" strokeWidth="2" strokeLinecap="round" />
      <line x1="32" y1="26" x2="32" y2="33" stroke="#34d399" strokeWidth="1.8" />

      {/* Conveyor assembly pipeline */}
      <rect x="9" y="45" width="46" height="6" rx="3" fill="#1e293b" stroke="#475569" strokeWidth="1.5" />
      <circle cx="15" cy="48" r="1.5" fill="#94a3b8" />
      <circle cx="26" cy="48" r="1.5" fill="#94a3b8" />
      <circle cx="38" cy="48" r="1.5" fill="#94a3b8" />
      <circle cx="49" cy="48" r="1.5" fill="#94a3b8" />

      {/* Brain #1 (raw node entering) */}
      <circle cx="17" cy="39" r="5" fill="#0f172a" stroke="#22d3ee" strokeWidth="1.5" />
      <path d="M14.5 39C14.5 37.5 16 36.8 17 37.8C18 36.8 19.5 37.5 19.5 39C19.5 40.4 18 41.2 17 40.5C16 41.2 14.5 40.4 14.5 39Z" stroke="#67e8f9" strokeWidth="1.2" />

      {/* Brain #2 (center energized brain being forged) */}
      <circle cx="32" cy="38" r="9.5" fill="url(#cnb-node)" opacity="0.45" />
      <circle cx="32" cy="38" r="6.2" fill="#064e3b" stroke="url(#cnb-glow)" strokeWidth="2" />
      <path
        d="M28.5 38C28.5 35.8 30.8 34.8 32 36.3C33.2 34.8 35.5 35.8 35.5 38C35.5 40.1 33.4 41.1 32 39.8C30.6 41.1 28.5 40.1 28.5 38Z"
        stroke="#ecfdf5"
        strokeWidth="1.4"
        strokeLinejoin="round"
      />

      {/* Brain #3 (finished output brain leaving line) */}
      <circle cx="47" cy="39" r="5.2" fill="#0f172a" stroke="#818cf8" strokeWidth="1.6" />
      <path d="M44.5 39C44.5 37.5 46 36.8 47 37.8C48 36.8 49.5 37.5 49.5 39C49.5 40.4 48 41.2 47 40.5C46 41.2 44.5 40.4 44.5 39Z" stroke="#c7d2fe" strokeWidth="1.2" />

      {/* Pipeline energy flow arrows */}
      <path d="M22.5 39H24.5" stroke="#34d399" strokeWidth="1.4" strokeLinecap="round" />
      <path d="M39.5 39H41.5" stroke="#818cf8" strokeWidth="1.4" strokeLinecap="round" />

      {/* Bottom status trace */}
      <path d="M12 56H24L27 53.5L31 57.5L34.5 54L38 56H52" stroke="url(#cnb-glow)" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
};
