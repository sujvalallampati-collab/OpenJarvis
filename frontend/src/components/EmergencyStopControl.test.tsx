import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { SafeModeStatus } from '../lib/api';
import { EmergencyStopControlView } from './EmergencyStopControl';

const running: SafeModeStatus = {
  stopped: false,
  reason: '',
  message: 'Running',
  shared: true,
};

describe('EmergencyStopControlView', () => {
  it('shows an always-visible emergency stop control', () => {
    const html = renderToStaticMarkup(
      <EmergencyStopControlView status={running} onStop={vi.fn()} />,
    );
    expect(html).toContain('Emergency stop');
    expect(html).toContain('Stop all OpenJarvis actions');
  });

  it('shows a clear stopped state and disables another stop request', () => {
    const stopped = { ...running, stopped: true, reason: 'test stop' };
    const html = renderToStaticMarkup(
      <EmergencyStopControlView status={stopped} onStop={vi.fn()} />,
    );
    expect(html).toContain('STOPPED');
    expect(html).toContain('STOPPED — new actions are blocked');
    expect(html).toContain('disabled=""');
  });

  it('warns when the stop marker is not shared', () => {
    const html = renderToStaticMarkup(
      <EmergencyStopControlView status={{ ...running, shared: false }} onStop={vi.fn()} />,
    );
    expect(html).toContain('Shared stop status is unavailable');
  });
});
