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

    public static SpringClock Instance { get; } = new();

    public bool IsRunning => _hooked;

    public void Activate(ISpringTickable channel)
    {
        if (!_active.Contains(channel))
            _active.Add(channel);

        if (!_hooked)
        {
            _lastFrameTime = _clock.Elapsed;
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
        }
    }

    private void OnRendering(object? sender, EventArgs e)
    {
        var now = _clock.Elapsed;
        double dt = (now - _lastFrameTime).TotalSeconds;
        _lastFrameTime = now;
        if (dt <= 0.0) dt = 1.0 / 60.0;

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
