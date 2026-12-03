interface ClipMindLogoProps {
  size?: number;
  className?: string;
}

/**
 * Polished "Timeline Jump" brand mark:
 * Three subtle memory-stream tracks with a precision deep-blue playhead jump marker.
 */
export function ClipMindLogo({ size = 22, className = '' }: ClipMindLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className={className}
    >
      {/* Top memory stream track */}
      <rect
        x="3"
        y="6.25"
        width="22"
        height="3"
        rx="1.5"
        fill="currentColor"
        fillOpacity="0.34"
      />
      {/* Active middle track — left & right of jump notch */}
      <rect
        x="3"
        y="12.5"
        width="6.5"
        height="3"
        rx="1.5"
        fill="currentColor"
        fillOpacity="0.92"
      />
      <rect
        x="16.5"
        y="12.5"
        width="8.5"
        height="3"
        rx="1.5"
        fill="currentColor"
        fillOpacity="0.92"
      />
      {/* Bottom memory stream track */}
      <rect
        x="3"
        y="18.75"
        width="16"
        height="3"
        rx="1.5"
        fill="currentColor"
        fillOpacity="0.34"
      />
      {/* Precision deep-blue playhead jump marker */}
      <rect
        x="11.5"
        y="4.5"
        width="3"
        height="19"
        rx="1.5"
        className="fill-[#1e3a8a] dark:fill-[#3b82f6]"
      />
    </svg>
  );
}
