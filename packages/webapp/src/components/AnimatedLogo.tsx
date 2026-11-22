import { motion, type Transition, useReducedMotion } from 'motion/react';
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { getHeroLayout } from '../constants.ts';

type AnimatedLogoProps = {
  phase: 'drawing' | 'moving';
  theme: 'light' | 'dark';
  onDrawComplete: () => void;
  onMoveComplete: () => void;
};

const SCALE = 9;

const COLORS = ['#ff0000', '#00ff00', '#0000ff'] as const;

const DURATIONS = {
  d: 0.7,
  t1: 0.5,
  t2: 0.5,
  o: 0.5,
  u1: 0.5,
  u2: 0.5,
  r1: 0.5,
  r2: 0.5,
} as const;

const DELAYS = {
  d: 0,
  t1: 0.35,
  t2: 0.35,
  o: 0.5,
  u1: 0.7,
  u2: 0.7,
  r1: 0.85,
  r2: 0.85,
} as const;

const CUBIC_BEZIER = [0.17, 0.17, 0, 1];

const animate = (letter: string, duration: number, delay: number) => {
  const jigger = Math.random() * 0.1 - 0.05; // Defines extra delay
  const newDuration = duration + jigger;
  const newDelay = Math.max(0, delay - jigger);
  const cubicBezier = CUBIC_BEZIER.map((value) => Math.min(1, Math.max(0, value + jigger))).join(
    ',',
  );
  return `dtour-${letter}-dash ${newDuration}s cubic-bezier(${cubicBezier}) ${newDelay}s forwards`;
};

const springTransition: Transition = {
  type: 'spring',
  stiffness: 200,
  damping: 30,
  mass: 1,
};

export const AnimatedLogo = ({
  phase,
  theme,
  onDrawComplete,
  onMoveComplete,
}: AnimatedLogoProps) => {
  const prefersReducedMotion = useReducedMotion();
  const drawFiredRef = useRef(false);
  const moveFiredRef = useRef(false);
  const [r2Ref, setR2Ref] = useState<SVGPathElement | null>(null);
  const [targetRect, setTargetRect] = useState<DOMRect | null>(null);
  const [initialRect, setInitialRect] = useState<{
    x: number;
    y: number;
    width: number;
    height: number;
  } | null>(null);

  // Measure toolbar logo target and compute initial (large) position.
  // If the target element is missing, fire onDrawComplete so the app
  // doesn't get stuck waiting for an animation that can never finish.
  const targetMissingRef = useRef(false);
  useLayoutEffect(() => {
    const targetEl = document.querySelector('[data-logo-target]');
    if (!targetEl) {
      targetMissingRef.current = true;
      return;
    }
    const rect = targetEl.getBoundingClientRect();
    setTargetRect(rect);

    const { logoWidth, contentTop } = getHeroLayout();
    const scale = Math.min(SCALE, logoWidth / rect.width);
    const width = rect.width * scale;
    const height = rect.height * scale;
    const x = (window.innerWidth - width) / 2;
    const y = contentTop - height;
    setInitialRect({ x, y, width, height });
  }, []);

  useEffect(() => {
    if (targetMissingRef.current) {
      onDrawComplete();
    }
  }, [onDrawComplete]);

  // Reduced motion: fire callbacks immediately
  useEffect(() => {
    if (prefersReducedMotion) {
      onDrawComplete();
    }
  }, [prefersReducedMotion, onDrawComplete]);

  useEffect(() => {
    if (prefersReducedMotion && phase === 'moving') {
      onMoveComplete();
    }
  }, [prefersReducedMotion, phase, onMoveComplete]);

  // Listen for CSS animation end on r1 (the last path to finish at 0.85s + 0.5s = 1.35s)
  useEffect(() => {
    if (!r2Ref) return;
    const handler = () => {
      if (drawFiredRef.current) return;
      drawFiredRef.current = true;
      onDrawComplete();
    };
    r2Ref.addEventListener('animationend', handler);
    return () => r2Ref.removeEventListener('animationend', handler);
  }, [r2Ref, onDrawComplete]);

  const handleMoveDone = useCallback(() => {
    if (moveFiredRef.current) return;
    moveFiredRef.current = true;
    onMoveComplete();
  }, [onMoveComplete]);

  if (!initialRect || !targetRect || prefersReducedMotion) return null;

  const blendClass = theme === 'light' ? 'mix-blend-multiply' : 'mix-blend-screen';
  const isMoving = phase === 'moving';

  // Compute transform-based animation: translate + scale from initial rect.
  // This avoids animating layout properties (left/top/width/height) which
  // trigger layout recalc every frame and cause jank.
  const scaleX = targetRect.width / initialRect.width;
  const scaleY = targetRect.height / initialRect.height;
  // Translate accounts for the scale pivot being at top-left (transform-origin: 0 0)
  const tx = targetRect.x - initialRect.x;
  const ty = targetRect.y - initialRect.y;

  // `absolute` (relative to the document), not `fixed`, so the hero logo
  // scrolls with the landing content when that content is taller than the
  // viewport. The rects above are measured at scroll 0, and once the logo
  // moves the content overlay unmounts, so the page is unscrolled again and
  // document and viewport coordinates coincide.
  return (
    <motion.div
      className="absolute z-30 text-dtour-highlight pointer-events-none will-change-transform"
      style={{
        left: initialRect.x,
        top: initialRect.y,
        width: initialRect.width,
        height: initialRect.height,
        transformOrigin: '0 0',
      }}
      initial={{ x: 0, y: 0, scaleX: 1, scaleY: 1 }}
      animate={isMoving ? { x: tx, y: ty, scaleX, scaleY } : { x: 0, y: 0, scaleX: 1, scaleY: 1 }}
      transition={isMoving ? springTransition : { duration: 0 }}
      onAnimationComplete={() => {
        if (isMoving) handleMoveDone();
      }}
    >
      <svg
        width="100%"
        height="100%"
        viewBox="0 0 31.2 9.1"
        xmlns="http://www.w3.org/2000/svg"
        xmlSpace="preserve"
        version="1.1"
        className={theme === 'light' ? 'mix-blend-multiply' : 'mix-blend-screen'}
      >
        <title>dtour</title>

        {/* Clip paths (prefixed IDs to avoid conflict with toolbar Logo) */}
        {/* Single path (nonzero winding) — Safari mis-unions clipPaths with multiple
            children, which clipped the d's foot. The inner bowl subpath is wound opposite
            the outer so it still punches the hole; the stem subpath unions cleanly. */}
        <clipPath id="anim-d">
          <path d="M3.036,8.82C2.413,8.82 1.875,8.67 1.422,8.369C0.968,8.068 0.618,7.66 0.371,7.143C0.123,6.626 0,6.044 0,5.396C0,4.744 0.124,4.161 0.373,3.646C0.621,3.131 0.974,2.725 1.432,2.427C1.89,2.129 2.432,1.98 3.06,1.98C3.694,1.98 4.227,2.129 4.66,2.427C5.093,2.725 5.42,3.132 5.643,3.647C5.865,4.162 5.976,4.745 5.976,5.396C5.976,6.043 5.864,6.624 5.642,7.141C5.419,7.658 5.089,8.067 4.653,8.368C4.217,8.669 3.678,8.82 3.036,8.82ZM2.96,7.684C3.372,7.684 3.708,7.587 3.967,7.392C4.226,7.197 4.417,6.928 4.538,6.583C4.659,6.238 4.72,5.843 4.72,5.396C4.72,4.947 4.659,4.55 4.537,4.207C4.415,3.864 4.227,3.596 3.973,3.404C3.719,3.212 3.395,3.116 3,3.116C2.585,3.116 2.244,3.218 1.975,3.421C1.706,3.624 1.507,3.898 1.378,4.243C1.249,4.588 1.184,4.972 1.184,5.396C1.184,5.824 1.249,6.211 1.378,6.557C1.507,6.903 1.703,7.177 1.965,7.38C2.227,7.583 2.559,7.684 2.96,7.684ZM6.187,8.682C5.998,8.644 5.821,8.587 5.656,8.513C5.348,8.374 5.115,8.153 4.956,7.852C4.817,7.584 4.743,7.312 4.734,7.035C4.725,6.758 4.72,6.444 4.72,6.092L4.72,0L5.976,0L5.976,6.028C5.976,6.289 5.979,6.516 5.985,6.708C5.991,6.9 6.032,7.061 6.108,7.192C6.156,7.275 6.214,7.346 6.281,7.405C6.463,7.217 6.718,7.1 7,7.1C7.552,7.1 8,7.548 8,8.1C8,8.652 7.552,9.1 7,9.1C6.665,9.1 6.369,8.935 6.187,8.682Z" />
        </clipPath>

        <clipPath id="anim-t">
          <path d="M 11.928 8.64 C 11.521 8.72 11.122 8.754 10.73 8.741 C 10.338 8.728 9.988 8.652 9.68 8.513 C 9.372 8.374 9.139 8.153 8.98 7.852 C 8.841 7.584 8.767 7.312 8.758 7.035 C 8.749 6.758 8.744 6.444 8.744 6.092 L 8.744 0.36 L 10 0.36 L 10 6.028 C 10 6.289 10.003 6.516 10.009 6.708 C 10.015 6.9 10.056 7.061 10.132 7.192 C 10.276 7.44 10.505 7.582 10.82 7.617 C 11.135 7.652 11.504 7.639 11.928 7.576 L 11.928 8.64 Z M 7.5 3.168 L 7.5 2.16 L 11.928 2.16 L 11.928 3.168 L 7.5 3.168 Z" />
        </clipPath>

        <clipPath id="anim-o">
          <path d="M 15.8 8.82 C 15.152 8.82 14.591 8.674 14.116 8.382 C 13.641 8.09 13.275 7.687 13.016 7.172 C 12.757 6.657 12.628 6.065 12.628 5.396 C 12.628 4.719 12.76 4.123 13.024 3.61 C 13.288 3.097 13.658 2.697 14.133 2.41 C 14.608 2.123 15.164 1.98 15.8 1.98 C 16.449 1.98 17.012 2.126 17.488 2.417 C 17.964 2.708 18.332 3.111 18.591 3.624 C 18.85 4.137 18.98 4.728 18.98 5.396 C 18.98 6.072 18.849 6.667 18.588 7.181 C 18.327 7.695 17.958 8.097 17.481 8.386 C 17.004 8.675 16.444 8.82 15.8 8.82 Z M 15.8 7.636 C 16.421 7.636 16.885 7.428 17.19 7.011 C 17.495 6.594 17.648 6.056 17.648 5.396 C 17.648 4.717 17.494 4.176 17.185 3.771 C 16.876 3.366 16.415 3.164 15.8 3.164 C 15.38 3.164 15.034 3.259 14.763 3.448 C 14.492 3.637 14.29 3.899 14.158 4.234 C 14.026 4.569 13.96 4.956 13.96 5.396 C 13.96 6.076 14.116 6.619 14.427 7.026 C 14.738 7.433 15.196 7.636 15.8 7.636 Z" />
        </clipPath>

        <clipPath id="anim-u">
          <path d="M 22.744 8.816 C 22.296 8.816 21.92 8.743 21.615 8.598 C 21.31 8.453 21.063 8.263 20.873 8.029 C 20.683 7.795 20.538 7.541 20.438 7.266 C 20.338 6.991 20.27 6.722 20.234 6.457 C 20.198 6.192 20.18 5.96 20.18 5.76 L 20.18 2.16 L 21.452 2.16 L 21.452 5.344 C 21.452 5.596 21.473 5.855 21.515 6.122 C 21.557 6.389 21.637 6.636 21.754 6.865 C 21.871 7.094 22.037 7.278 22.251 7.418 C 22.465 7.558 22.744 7.628 23.088 7.628 C 23.313 7.628 23.526 7.59 23.725 7.515 C 23.924 7.44 24.099 7.32 24.25 7.156 C 24.401 6.992 24.519 6.776 24.606 6.508 C 24.693 6.24 24.736 5.915 24.736 5.532 L 25.516 5.824 C 25.516 6.412 25.406 6.931 25.186 7.381 C 24.966 7.831 24.65 8.183 24.237 8.436 C 23.824 8.689 23.327 8.816 22.744 8.816 Z M 24.884 8.64 L 24.884 6.768 L 24.736 6.768 L 24.736 2.16 L 26 2.16 L 26 8.64 L 24.884 8.64 Z" />
        </clipPath>

        <clipPath id="anim-r">
          <path d="M 27.68 8.64 L 27.68 2.16 L 28.796 2.16 L 28.796 3.732 L 28.64 3.528 C 28.719 3.32 28.822 3.129 28.95 2.956 C 29.078 2.783 29.227 2.64 29.396 2.528 C 29.559 2.407 29.742 2.313 29.945 2.247 C 30.148 2.181 30.356 2.141 30.568 2.127 C 30.78 2.113 30.983 2.124 31.176 2.16 L 31.176 3.336 C 30.967 3.279 30.733 3.262 30.474 3.287 C 30.215 3.312 29.979 3.395 29.764 3.536 C 29.56 3.665 29.398 3.825 29.279 4.014 C 29.16 4.203 29.074 4.413 29.022 4.643 C 28.97 4.873 28.944 5.115 28.944 5.368 L 28.944 8.64 L 27.68 8.64 Z" />
        </clipPath>

        {/* Stroke paths with CSS draw-on animation */}

        {/* d — path reversed so draw uses positive dashoffset (Safari rejects negative
            dashoffset in keyframes). Endpoint overshoots the foot (the trailing L8.6,8.112)
            so the stroke body fills the bottom-right corner; the clip trims the overshoot.
            This avoids relying on the square cap's projection, which Safari renders as a
            butt cap under clip-path. The overshoot makes the true path length ~27.5, so
            anim-d's stroke-dasharray must exceed that (Safari ignores pathLength here). */}
        <g className="isolate">
          {COLORS.map((color) => (
            <path
              key={color}
              className={`anim-d ${blendClass}`}
              fill="none"
              stroke={color}
              strokeLinecap="square"
              clipPath="url(#anim-d)"
              d="M5.348,0L5.348,5.396C5.348,5.943 5.262,6.431 5.09,6.862C4.918,7.293 4.658,7.632 4.31,7.88C3.963,8.128 3.525,8.252 2.998,8.252C2.486,8.252 2.051,8.127 1.694,7.875C1.336,7.623 1.063,7.282 0.875,6.85C0.686,6.419 0.592,5.934 0.592,5.396C0.592,4.858 0.687,4.375 0.876,3.945C1.064,3.515 1.34,3.175 1.704,2.924C2.067,2.674 2.509,2.548 3.03,2.548C3.545,2.548 3.973,2.671 4.317,2.916C4.66,3.161 4.918,3.498 5.09,3.927C5.262,4.356 5.348,4.846 5.348,5.396C5.348,5.396 5.348,6.855 5.348,6.858C5.373,7.358 5.667,7.671 6.028,7.882C6.518,8.169 6.775,8.098 7.028,8.1L8.6,8.112"
              style={{ animation: animate('d', DURATIONS.d, DELAYS.d) }}
            />
          ))}
        </g>

        {/* t1 (crossbar) */}
        <g className="isolate">
          {COLORS.map((color) => (
            <path
              key={color}
              className={`anim-t1 ${blendClass}`}
              fill="none"
              stroke={color}
              strokeWidth={1.008}
              clipPath="url(#anim-t)"
              d="M 7.5 2.664 L 11.928 2.664"
              style={{ animation: animate('t1', DURATIONS.t1, DELAYS.t1) }}
            />
          ))}
        </g>

        {/* t2 (vertical) */}
        <g className="isolate">
          {COLORS.map((color) => (
            <path
              key={color}
              className={`anim-t2 ${blendClass}`}
              fill="none"
              stroke={color}
              clipPath="url(#anim-t)"
              d="M9.372,0.36L9.372,6.06C9.375,6.294 9.375,6.48 9.377,6.708C9.382,7.249 9.522,7.587 9.935,7.882C10.232,8.094 11.274,8.21 11.928,8.153"
              style={{ animation: animate('t2', DURATIONS.t2, DELAYS.t2) }}
            />
          ))}
        </g>

        {/* o */}
        <g className="isolate">
          {COLORS.map((color) => (
            <path
              key={color}
              className={`anim-o ${blendClass}`}
              fill="none"
              stroke={color}
              strokeWidth={2}
              clipPath="url(#anim-o)"
              d="M 15.8 2.568 C 17.189 2.568  18.314 3.834  18.314 5.396 C 18.314 6.958  17.189 8.224  15.8 8.224 C 14.411 8.224  13.286 6.958  13.286 5.396 C 13.286 3.834  14.411 2.568  15.8 2.568 Z"
              style={{ animation: animate('o', DURATIONS.o, DELAYS.o) }}
            />
          ))}
        </g>

        {/* u1 (bowl) */}
        <g className="isolate">
          {COLORS.map((color) => (
            <path
              key={color}
              className={`anim-u1 ${blendClass}`}
              fill="none"
              stroke={color}
              strokeWidth={1.5}
              clipPath="url(#anim-u)"
              d="M20.816,2.16L20.816,5.532C20.816,5.915 20.859,6.24 20.946,6.508C21.033,6.776 21.405,7.561 21.555,7.725C21.706,7.889 22.031,8.029 22.23,8.104C22.429,8.179 22.819,8.212 23.044,8.212C23.388,8.212 23.673,8.161 23.898,8.039C24.186,7.883 24.456,7.708 24.718,7.35C24.87,7.143 24.904,6.745 24.979,6.462C25.051,6.187 25.097,5.87 25.163,5.562"
              style={{ animation: animate('u1', DURATIONS.u1, DELAYS.u1) }}
            />
          ))}
        </g>

        {/* u2 (stem) */}
        <g className="isolate">
          {COLORS.map((color) => (
            <path
              key={color}
              className={`anim-u2 ${blendClass}`}
              fill="none"
              stroke={color}
              strokeWidth={1.4}
              clipPath="url(#anim-u)"
              d="M 25.442 2.16 L 25.442 8.64"
              style={{ animation: animate('u2', DURATIONS.u2, DELAYS.u2) }}
            />
          ))}
        </g>

        {/* r1 (stem) */}
        <g className="isolate">
          {COLORS.map((color) => (
            <path
              key={color}
              className={`anim-r1 ${blendClass}`}
              fill="none"
              stroke={color}
              strokeWidth={1.116}
              clipPath="url(#anim-r)"
              d="M 28.238 2.16 L 28.238 8.64"
              style={{ animation: animate('r1', DURATIONS.r1, DELAYS.r1) }}
            />
          ))}
        </g>

        {/* r2 (arm) — LAST to finish, triggers onDrawComplete via animationend */}
        <g className="isolate">
          {COLORS.map((color, index) => (
            <path
              key={color}
              ref={index === COLORS.length - 1 ? (el) => setR2Ref(el) : null}
              className={`anim-r2 ${blendClass}`}
              fill="none"
              stroke={color}
              strokeWidth={1.5}
              clipPath="url(#anim-r)"
              d="M28.312,8.64L28.312,5.368C28.312,5.115 28.338,4.873 28.39,4.643C28.442,4.413 28.528,4.203 28.647,4.014C28.766,3.825 29.028,3.476 29.206,3.313C29.412,3.124 29.825,2.848 30.102,2.768C30.352,2.696 30.991,2.638 31.4,2.695"
              style={{ animation: animate('r2', DURATIONS.r2, DELAYS.r2) }}
            />
          ))}
        </g>
      </svg>
    </motion.div>
  );
};
