import { useId } from 'react';

interface AgenticLogoProps {
  size?: number;
  className?: string;
}

export function AgenticLogo({ size = 22, className = '' }: AgenticLogoProps) {
  const maskId = useId();

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 22 22"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="Agentic Logo"
      className={`shrink-0 ${className}`}
    >
      <defs>
        <mask id={maskId}>
          <rect width="22" height="22" fill="black" />
          <circle cx="11" cy="11" r="9.5" fill="white" />
          {/* Negative-space geometric chevron/apex pointing top-right */}
          <path
            d="M8.3 7.4H14.6V13.7"
            stroke="black"
            strokeWidth="2.05"
            strokeLinecap="butt"
            strokeLinejoin="miter"
            fill="none"
          />
          {/* Single concentric thin arc cutout in opposite lower-left quadrant */}
          <path
            d="M10.51 16.58A5.6 5.6 0 0 1 5.42 11.49"
            stroke="black"
            strokeWidth="1.65"
            strokeLinecap="butt"
            fill="none"
          />
        </mask>
      </defs>
      <circle cx="11" cy="11" r="9.5" fill="#F7F8F8" mask={`url(#${maskId})`} />
    </svg>
  );
}
