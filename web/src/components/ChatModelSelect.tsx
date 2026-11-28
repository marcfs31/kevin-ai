import { useId } from 'react';
import { useI18n } from '../i18n';
import type { ModelEntry } from '../lib/api';

/** The model one conversation is sent to, each with the context window the server reports for it. */
export function ChatModelSelect({ models, value, disabled, onChange, placeholder }: {
  models: ModelEntry[];
  value: string;
  disabled: boolean;
  onChange: (id: string) => void;
  /** Shown selected when the saved model is not one of `models`, so choosing a listed model still fires a change. */
  placeholder?: string;
}) {
  const { t } = useI18n();
  const id = useId();
  const local = models.filter((m) => m.source !== 'api');
  const api = models.filter((m) => m.source === 'api');
  const option = (m: ModelEntry) => {
    const name = m.source === 'api' ? m.id.replace(/^api:(?:[^:]+:)?/, '') : m.id;
    return (
      <option key={m.id} value={m.id}>
        {m.contextLength === null ? t('chatModel.optionNoContext', { model: name }) : t('chatModel.option', { model: name, n: m.contextLength })}
      </option>
    );
  };
  return (
    <span className="chat-model">
      <label htmlFor={id}>{t('chatModel.label')}</label>
      <select id={id} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {placeholder && (
          <option value="" disabled>
            {placeholder}
          </option>
        )}
        <optgroup label={t('chatModel.groupLocal')}>{local.map(option)}</optgroup>
        {api.length > 0 && <optgroup label={t('chatModel.groupApi')}>{api.map(option)}</optgroup>}
      </select>
    </span>
  );
}
