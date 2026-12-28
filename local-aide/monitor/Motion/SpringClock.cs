using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Windows.Media;

namespace LocalAideMonitor.Motion;

public interface ISpringTickable
{
    bool Step(double dtSeconds);
}

public sealed class SpringClock
{
    private readonly List<ISpringTickable> _active = new();
    private readonly List<ISpringTickable> _scratch = new();
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private TimeSpan _lastFrameTime;
    private bool _hooked;
    private bool _justHooked;

    // Cap per-frame integration so a heavy content slide measuring for 100-300ms
    // never teleports a spring pill past its visible glide on Frame 1.
    public const double MaxFrameStepSeconds = 1.0 / 60.0;
    public const double FirstFrameStepSeconds = 1.0 / 120.0;

    public static SpringClock Instance { get; } = new();

    public bool IsRunning => _hooked;

    public static double ClampFrameDelta(double rawDtSeconds, bool isFirstFrameAfterHook)
    {
        if (isFirstFrameAfterHook)
            return FirstFrameStepSeconds;
        if (rawDtSeconds <= 0.0 || double.IsNaN(rawDtSeconds) || double.IsInfinity(rawDtSeconds))
            return MaxFrameStepSeconds;
        return Math.Clamp(rawDtSeconds, 1.0 / 240.0, MaxFrameStepSeconds);
    }

    public void Activate(ISpringTickable channel)
    {
        if (!_active.Contains(channel))
            _active.Add(channel);

        if (!_hooked)
        {
            _lastFrameTime = _clock.Elapsed;
            _justHooked = true;
            CompositionTarget.Rendering += OnRendering;
            _hooked = true;
        }
    }

    public void Deactivate(ISpringTickable channel)
    {
        _active.Remove(channel);
        if (_active.Count == 0 && _hooked)
        {
            CompositionTarget.Rendering -= OnRendering;
            _hooked = false;
            _justHooked = false;
        }
    }

    private void OnRendering(object? sender, EventArgs e)
    {
        var now = _clock.Elapsed;
        double rawDt = (now - _lastFrameTime).TotalSeconds;
        _lastFrameTime = now;
        double dt = ClampFrameDelta(rawDt, _justHooked);
        _justHooked = false;

        _scratch.Clear();
        _scratch.AddRange(_active);

        for (int i = 0; i < _scratch.Count; i++)
        {
            var ch = _scratch[i];
            if (!ch.Step(dt))
            {
                _active.Remove(ch);
            }
        }

        if (_active.Count == 0 && _hooked)
        {
            CompositionTarget.Rendering -= OnRendering;
            _hooked = false;
        }
    }
}
