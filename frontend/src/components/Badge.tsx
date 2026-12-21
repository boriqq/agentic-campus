import type { ReactNode } from 'react';

export type BadgeTone = 'pos' | 'warn' | 'neg' | 'neu' | 'brand' | 'teal';

const TONE_STYLES: Record<BadgeTone, string> = {
  pos: 'bg-[#13261D] text-[#6EE7B7]',
  neg: 'bg-[#2B1416] text-[#F87171]',
  warn: 'bg-[#281E0E] text-[#FBBF24]',
  neu: 'bg-[#1E2026] text-[#C8CDD5]',
  brand: 'bg-[#1E2026] text-[#F7F8F8]',
  teal: 'bg-[#102826] text-[#2DD4BF]',
};

const DOT_STYLES: Record<BadgeTone, string> = {
  pos: 'bg-[#30A46C]',
  neg: 'bg-[#E5484D]',
  warn: 'bg-[#E5A00D]',
  neu: 'bg-[#8A8F98]',
  brand: 'bg-[#F7F8F8]',
  teal: 'bg-[#2DD4BF]',
};

interface BadgeProps {
  tone?: BadgeTone;
  mono?: boolean;
  dot?: boolean;
  className?: string;
  children: ReactNode;
}

export function Badge({
  tone = 'neu',
  mono = false,
  dot = false,
  className = '',
  children,
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-[4px] px-1.5 py-0.5 text-[11px] font-medium leading-4 ${
        mono ? 'num' : ''
      } ${TONE_STYLES[tone]} ${className}`}
    >
      {dot && <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${DOT_STYLES[tone]}`} />}
      {children}
    </span>
  );
}
