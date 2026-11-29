import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { useI18n } from '../i18n';
import { ApiError } from '../lib/api';
import { startRemoteServe, type ServeModelId } from '../lib/serve';
import {
  stockOptions,
  ctxPresetsFor,
  formatCtxPreset,
  isUncensoredServeModel,
  matchServeModel,
  serveModelLabel,
  showsVisionServeMark,
  uncensoredOptions,
} from '../lib/serveModels';
import { UncensoredMark } from './UncensoredMark';
import { VisionMark } from './VisionMark';
import { ApiKeyControl } from './ApiKeyControl';
import { draftToOptions, EMPTY_SERVE_DRAFT } from './ServerPanel';

type Status =
  | { kind: 'idle' }
  | { kind: 'starting'; model: ServeModelId }
  | { kind: 'error'; message: string; detail?: string };

interface Props {
  /** The model the server reports, or null when it cannot be reached: the picker is then how to start one. */
  modelName: string | null;
  contextLength: number | null;
  /** Vision status from `/v1/models` when `modelName` is the running model. */
  vision?: 'ok' | 'unavailable' | 'unknown' | null;
  busy: boolean;
  onStarted: () => void;
  /** A key saved from this picker turns the internet on and reloads models. */
  onApiSaved?: () => void;
  onApiCleared?: () => void;
}

export function ModelCtxPicker({ modelName, contextLength, vision = null, busy, onStarted, onApiSaved, onApiCleared }: Props) {
  const { t, locale } = useI18n();
  const uid = useId();
  const panelId = `${uid}-panel`;
  const titleId = `${uid}-title`;
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const [model, setModel] = useState<ServeModelId>(() => matchServeModel(modelName) ?? 'qwen');
  const [ctxPreset, setCtxPreset] = useState<number | null>(null);
  const [status, setStatus] = useState<Status>({ kind: 'idle' });
  const starting = status.kind === 'starting';
  const disabled = busy || starting;

  const presets = ctxPresetsFor(model, modelName, contextLength);
  const selectedCtx = ctxPreset !== null && presets.includes(ctxPreset) ? ctxPreset : null;

  const close = useCallback(() => {
    setOpen(false);
    if (status.kind === 'error') setStatus({ kind: 'idle' });
  }, [status.kind]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        close();
        triggerRef.current?.focus();
      }
    };
    const onPointer = (e: MouseEvent) => {
      const root = rootRef.current;
      if (root && e.target instanceof Node && !root.contains(e.target)) {
        close();
        triggerRef.current?.focus();
      }
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('mousedown', onPointer);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('mousedown', onPointer);
    };
  }, [open, close]);

  const renderModelChoice = (id: ServeModelId) => {
    const label = serveModelLabel(id, locale);
    const showVision = showsVisionServeMark(id, modelName, vision);
    return (
      <button
        key={id}
        type="button"
        className={[
          isUncensoredServeModel(id) || showVision ? 'has-model-mark' : '',
          isUncensoredServeModel(id) ? 'has-uncensored-warn' : '',
        ].filter(Boolean).join(' ') || undefined}
        aria-pressed={model === id}
        disabled={disabled}
        onClick={() => {
          setModel(id);
          const next = ctxPresetsFor(id, modelName, contextLength);
          if (ctxPreset !== null && !next.includes(ctxPreset)) setCtxPreset(null);
        }}
      >
        <span className="model-choice-label">{label}</span>
        {(showVision || isUncensoredServeModel(id)) && (
          <span className="model-marks">
            {showVision && <VisionMark />}
            {isUncensoredServeModel(id) && <UncensoredMark />}
          </span>
        )}
      </button>
    );
  };

  const start = async () => {
    const draft = {
      ...EMPTY_SERVE_DRAFT,
      ctx: selectedCtx === null ? '' : String(selectedCtx),
    };
    const opts = draftToOptions(model, draft);
    if (!opts) {
      setStatus({ kind: 'error', message: t('serve.badParams') });
      return;
    }
    if (!window.confirm(t('serve.confirm', { model: serveModelLabel(model, locale) }))) return;
    setStatus({ kind: 'starting', model });
    try {
      const result = await startRemoteServe(opts);
      if (!result.ok) {
        setStatus({ kind: 'error', message: t('serve.failed'), detail: result.error || undefined });
        return;
      }
      setStatus({ kind: 'idle' });
      onStarted();
      setOpen(false);
      triggerRef.current?.focus();
    } catch (e) {
      if (e instanceof ApiError && e.status === 0) {
        setStatus({ kind: 'error', message: t('error.network') });
        return;
      }
      const detail = e instanceof Error ? e.message : '';
      setStatus({ kind: 'error', message: t('serve.failed'), detail: detail || undefined });
    }
  };

  return (
    <div className="model-picker" ref={rootRef}>
      <button
        type="button"
        className="model-picker-trigger"
        ref={triggerRef}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        aria-label={modelName === null ? t('picker.startNone') : `${t('server.ok', { model: modelName })}. ${t('picker.open')}`}
        disabled={disabled}
        onClick={() => setOpen((o) => !o)}
      >
        {modelName === null ? t('picker.startNone') : t('server.ok', { model: modelName })}
      </button>
      {open && (
        <div
          id={panelId}
          role="dialog"
          aria-modal="false"
          aria-labelledby={titleId}
          className="model-picker-panel"
        >
          <h2 id={titleId} className="model-picker-title">
            {t('picker.title')}
          </h2>
          <div className="model-picker-section">
            <ApiKeyControl onSaved={() => onApiSaved?.()} onCleared={() => onApiCleared?.()} />
          </div>
          <div className="model-picker-section">
            <h3>{t('picker.model')}</h3>
            <div className="model-picker-groups" role="group" aria-label={t('picker.model')}>
              <div className="model-picker-group">
                <h4 id={`${uid}-stock`} className="model-picker-group-title">{t('picker.modelGroupStock')}</h4>
                <div className="model-picker-choices" aria-labelledby={`${uid}-stock`}>
                  {stockOptions.map(({ id }) => renderModelChoice(id))}
                </div>
              </div>
              <div className="model-picker-group">
                <h4 id={`${uid}-uncensored`} className="model-picker-group-title">{t('picker.modelGroupUncensored')}</h4>
                <div className="model-picker-choices" aria-labelledby={`${uid}-uncensored`}>
                  {uncensoredOptions.map(({ id }) => renderModelChoice(id))}
                </div>
              </div>
            </div>
          </div>
          <div className="model-picker-section">
            <h3>{t('picker.ctx')}</h3>
            <div className="model-picker-choices" role="radiogroup" aria-label={t('picker.ctx')}>
              {presets.map((size) => {
                const auto = size === null;
                const label = auto
                  ? t('picker.ctxAuto')
                  : t('picker.ctxSize', { label: formatCtxPreset(size) });
                const selected = selectedCtx === size;
                return (
                  <button
                    key={auto ? 'auto' : size}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    disabled={disabled}
                    onClick={() => setCtxPreset(size)}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>
          <button type="button" className="primary" disabled={disabled} onClick={() => void start()}>
            {starting ? t('serve.starting', { model: serveModelLabel(status.model, locale) }) : t('picker.start')}
          </button>
          {status.kind === 'error' && (
            <>
              <p className="error" role="alert">
                {status.message}
              </p>
              {status.detail && <pre className="serve-log">{status.detail}</pre>}
            </>
          )}
        </div>
      )}
    </div>
  );
}
