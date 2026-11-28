import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { I18nProvider } from '../i18n';
import type { ModelEntry } from '../lib/api';
import { ChatModelSelect } from './ChatModelSelect';

const local: ModelEntry = { id: 'qwen', contextLength: 8192, vision: 'unknown', maxPixels: null, pixelsPerToken: null, tokensPerImage: null, source: 'local' };
const api: ModelEntry = { ...local, id: 'api:gpt-4.1-mini', contextLength: null, source: 'api' };

describe('ChatModelSelect', () => {
  it('groups local and API models', () => {
    render(
      <I18nProvider locale="en">
        <ChatModelSelect models={[local, api]} value="qwen" disabled={false} onChange={() => {}} />
      </I18nProvider>,
    );
    expect(screen.getByRole('group', { name: 'On this machine' })).toBeTruthy();
    expect(screen.getByRole('group', { name: 'API' })).toBeTruthy();
    const apiOption = screen.getByRole('option', { name: /gpt-4\.1-mini/ }) as HTMLOptionElement;
    expect(apiOption.value).toBe('api:gpt-4.1-mini');
    expect(apiOption.textContent).not.toContain('api:');
  });

  it('shows the bare name of a provider-scoped model', () => {
    const scoped: ModelEntry = { ...api, id: 'api:openai:gpt-4.1-mini' };
    render(
      <I18nProvider locale="en">
        <ChatModelSelect models={[scoped]} value="api:openai:gpt-4.1-mini" disabled={false} onChange={() => {}} />
      </I18nProvider>,
    );
    const option = screen.getByRole('option', { name: /gpt-4\.1-mini/ }) as HTMLOptionElement;
    expect(option.value).toBe('api:openai:gpt-4.1-mini');
    expect(option.textContent).not.toContain('openai');
    expect(option.textContent).toContain('gpt-4.1-mini');
  });
});
