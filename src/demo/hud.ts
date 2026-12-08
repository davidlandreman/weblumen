import type {
  LumenQualityPreset,
  LumenRenderMode,
  LumenStats,
  LumenVizMode,
} from '../lib/types.js';

export interface HudCallbacks {
  onSelectHour: (hour: number) => void;
  onToggleTimeCycle: (playing: boolean) => void;
  onSelectRenderMode: (mode: LumenRenderMode) => void;
  onSelectVizMode: (mode: LumenVizMode) => void;
  onSelectCameraPreset: (id: string) => void;
  onSelectQuality: (preset: LumenQualityPreset) => void;
  onGiIntensity: (v: number) => void;
  onMultiBounce: (v: number) => void;
  onReflectionIntensity: (v: number) => void;
  onDirectIntensity: (v: number) => void;
}

export class DemoHUD {
  private readonly elBadge = document.getElementById('backend-badge')!;
  private readonly elFps = document.getElementById('stat-fps')!;
  private readonly elRays = document.getElementById('stat-rays')!;
  private readonly elVoxels = document.getElementById('stat-voxels')!;
  private readonly elLights = document.getElementById('stat-lights')!;
  private readonly elHourReadout = document.getElementById('hour-readout')!;
  private readonly elHourSlider = document.getElementById('hour-slider') as HTMLInputElement;
  private readonly elPlayBtn = document.getElementById('time-play-btn') as HTMLButtonElement | null;
  private _isPlaying = false;

  constructor(callbacks: HudCallbacks) {
    const timePresetsEl = document.getElementById('time-presets');
    if (timePresetsEl) {
      const presetBtns = Array.from(
        timePresetsEl.querySelectorAll<HTMLButtonElement>('button[data-hour]')
      );
      for (const btn of presetBtns) {
        btn.addEventListener('click', () => {
          this.setTimeCyclePlaying(false);
          callbacks.onToggleTimeCycle(false);
          const h = parseFloat(btn.dataset.hour || '11');
          this.setHour(h);
          callbacks.onSelectHour(h);
        });
      }
    }

    if (this.elPlayBtn) {
      this.elPlayBtn.addEventListener('click', () => {
        const next = !this._isPlaying;
        this.setTimeCyclePlaying(next);
        callbacks.onToggleTimeCycle(next);
      });
    }

    this.elHourSlider.addEventListener('input', () => {
      if (this._isPlaying) {
        this.setTimeCyclePlaying(false);
        callbacks.onToggleTimeCycle(false);
      }
      const h = parseFloat(this.elHourSlider.value);
      this.updateHourLabel(h);
      callbacks.onSelectHour(h);
    });

    this.wireButtonGroup('render-modes', (btn) => {
      callbacks.onSelectRenderMode(btn.dataset.mode as LumenRenderMode);
    });

    this.wireButtonGroup('viz-modes', (btn) => {
      callbacks.onSelectVizMode(btn.dataset.viz as LumenVizMode);
    });

    this.wireButtonGroup('camera-presets', (btn) => {
      callbacks.onSelectCameraPreset(btn.dataset.cam || 'hero');
    });

    this.wireButtonGroup('quality-presets', (btn) => {
      callbacks.onSelectQuality(btn.dataset.quality as LumenQualityPreset);
    });

    this.wireSlider('gi-slider', 'gi-val', callbacks.onGiIntensity);
    this.wireSlider('bounce-slider', 'bounce-val', callbacks.onMultiBounce);
    this.wireSlider('refl-slider', 'refl-val', callbacks.onReflectionIntensity);
    this.wireSlider('direct-slider', 'direct-val', callbacks.onDirectIntensity);
  }

  public setBackendBadge(text: string): void {
    this.elBadge.textContent = text;
  }

  public setTimeCyclePlaying(playing: boolean): void {
    this._isPlaying = playing;
    if (this.elPlayBtn) {
      this.elPlayBtn.classList.toggle('active', playing);
      this.elPlayBtn.textContent = playing ? '⏸ 6s' : '▶ 6s';
    }
  }

  public setHour(hour: number): void {
    this.elHourSlider.value = String(hour);
    this.updateHourLabel(hour);
    const el = document.getElementById('time-presets');
    if (el) {
      for (const btn of Array.from(el.querySelectorAll<HTMLButtonElement>('button[data-hour]'))) {
        const bh = parseFloat(btn.dataset.hour || '-99');
        btn.classList.toggle('active', !this._isPlaying && Math.abs(bh - hour) < 0.25);
      }
    }
  }

  public setActiveRenderMode(mode: LumenRenderMode): void {
    this.markActive('render-modes', 'mode', mode);
  }

  public setActiveVizMode(viz: LumenVizMode): void {
    this.markActive('viz-modes', 'viz', viz);
  }

  public setActiveCamera(id: string): void {
    this.markActive('camera-presets', 'cam', id);
  }

  public setActiveQuality(q: LumenQualityPreset): void {
    this.markActive('quality-presets', 'quality', q);
  }

  public updateStats(stats: LumenStats): void {
    this.elFps.textContent = `${stats.smoothedFps.toFixed(1)} (${stats.activeQualityTier})`;
    this.elRays.textContent = `${(stats.totalCascadeRays / 1000).toFixed(1)}k · ${stats.cascadeCount}C`;
    this.elVoxels.textContent = `${stats.voxelResolution.join('×')}`;
    this.elLights.textContent = `${stats.activeLightCount} · ${stats.screenTiles[0]}×${stats.screenTiles[1]}`;
  }

  private updateHourLabel(hour: number): void {
    const h = Math.floor(hour) % 24;
    const m = Math.floor((hour - Math.floor(hour)) * 60);
    this.elHourReadout.textContent = `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
  }

  private wireButtonGroup(containerId: string, onClick: (btn: HTMLButtonElement) => void): void {
    const el = document.getElementById(containerId);
    if (!el) return;
    const buttons = Array.from(el.querySelectorAll<HTMLButtonElement>('button'));
    for (const btn of buttons) {
      btn.addEventListener('click', () => {
        for (const b of buttons) b.classList.remove('active');
        btn.classList.add('active');
        onClick(btn);
      });
    }
  }

  private markActive(containerId: string, dataKey: string, value: string): void {
    const el = document.getElementById(containerId);
    if (!el) return;
    for (const btn of Array.from(el.querySelectorAll<HTMLButtonElement>('button'))) {
      btn.classList.toggle('active', btn.dataset[dataKey] === value);
    }
  }

  private wireSlider(sliderId: string, valId: string, cb: (v: number) => void): void {
    const input = document.getElementById(sliderId) as HTMLInputElement | null;
    const label = document.getElementById(valId);
    if (!input) return;
    input.addEventListener('input', () => {
      const v = parseFloat(input.value);
      if (label) label.textContent = v.toFixed(2);
      cb(v);
    });
  }
}
