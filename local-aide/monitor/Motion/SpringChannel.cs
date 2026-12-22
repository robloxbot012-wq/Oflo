using System;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Motion;

public sealed class SpringChannel : ISpringTickable
{
    private readonly Action<double> _apply;
    private readonly double _posEps;
    private readonly double _velEps;
    private SpringSpec _spec;

    public SpringChannel(
        double initialValue,
        Action<double> apply,
        SpringSpec? defaultSpec = null,
        double positionEpsilon = SpringSolver.DefaultPositionEpsilon,
        double velocityEpsilon = SpringSolver.DefaultVelocityEpsilon)
    {
        Value = initialValue;
        Target = initialValue;
        _apply = apply;
        _spec = defaultSpec ?? SpringSpec.UiDefault;
        _posEps = positionEpsilon;
        _velEps = velocityEpsilon;
    }

    public double Value { get; private set; }
    public double Velocity { get; private set; }
    public double Target { get; private set; }
    public bool IsActive { get; private set; }

    public void SetImmediate(double value, double velocity = 0.0)
    {
        SpringClock.Instance.Deactivate(this);
        IsActive = false;
        Value = value;
        Target = value;
        Velocity = velocity;
        _apply(value);
    }

    public void SetTarget(double target, SpringSpec? specOverride = null, double? initialVelocityOverride = null)
    {
        Target = target;
        if (specOverride.HasValue) _spec = specOverride.Value;
        if (initialVelocityOverride.HasValue) Velocity = initialVelocityOverride.Value;

        if (ThemeManager.Instance.IsReducedMotion)
        {
            SetImmediate(target, 0.0);
            return;
        }

        if (Math.Abs(Value - Target) <= _posEps && Math.Abs(Velocity) <= _velEps)
        {
            SetImmediate(Target, 0.0);
            return;
        }

        IsActive = true;
        SpringClock.Instance.Activate(this);
    }

    public bool Step(double dtSeconds)
    {
        var next = SpringSolver.Step(Value, Velocity, Target, dtSeconds, _spec, _posEps, _velEps);
        Value = next.Position;
        Velocity = next.Velocity;
        _apply(Value);

        if (next.IsSettled)
        {
            IsActive = false;
            return false;
        }
        return true;
    }
}
