using System;

namespace LocalAideMonitor.Motion;

public readonly record struct SpringSpec(double DampingRatio, double ResponseSeconds)
{
    /// <summary>Critically damped UI state transition (zero overshoot): nav pill, sidebar, progress.</summary>
    public static readonly SpringSpec UiDefault = new(1.0, 0.34);

    /// <summary>Snappy critically damped segmented thumb / indicator.</summary>
    public static readonly SpringSpec Indicator = new(1.0, 0.28);

    /// <summary>Instant pointer-down tactile press feedback: scale(0.97).</summary>
    public static readonly SpringSpec PressFeedback = new(1.0, 0.14);

    /// <summary>Under-damped momentum spring: ONLY for flick/drag release (MiniBar snap).</summary>
    public static readonly SpringSpec MomentumSnap = new(0.80, 0.36);

    /// <summary>Apple Liquid Glass droplet glide: crisp, clearly legible glide with soft fluid settle.</summary>
    public static readonly SpringSpec LiquidGlass = new(0.90, 0.19);

    /// <summary>Viscous optical light refraction spring for cursor-tracked specular caustics and Fresnel rims.</summary>
    public static readonly SpringSpec LiquidLight = new(1.0, 0.22);

    /// <summary>Tactile glass gel lift / press compression spring.</summary>
    public static readonly SpringSpec LiquidLift = new(0.86, 0.16);
}

public readonly record struct SpringState(double Position, double Velocity, bool IsSettled);

public static class SpringSolver
{
    public const double DefaultPositionEpsilon = 0.05;
    public const double DefaultVelocityEpsilon = 0.05;

    /// <summary>
    /// Exact closed-form step from (current, velocity) toward target over dt seconds.
    /// Unconditionally stable across 60Hz-240Hz frame intervals.
    /// </summary>
    public static SpringState Step(
        double current,
        double velocity,
        double target,
        double dt,
        SpringSpec spec,
        double positionEpsilon = DefaultPositionEpsilon,
        double velocityEpsilon = DefaultVelocityEpsilon)
    {
        if (dt <= 0.0) return new SpringState(current, velocity, false);
        dt = Math.Min(dt, 0.05);

        double x0 = current - target;
        double v0 = velocity;
        double zeta = Math.Max(0.05, spec.DampingRatio);
        double omega = (2.0 * Math.PI) / Math.Max(0.04, spec.ResponseSeconds);

        double x, v;

        if (Math.Abs(zeta - 1.0) < 1e-4)
        {
            double decay = Math.Exp(-omega * dt);
            double a = x0;
            double b = v0 + omega * x0;
            x = (a + b * dt) * decay;
            v = (b - omega * (a + b * dt)) * decay;
        }
        else if (zeta < 1.0)
        {
            double omegaD = omega * Math.Sqrt(1.0 - zeta * zeta);
            double decay = Math.Exp(-zeta * omega * dt);
            double cos = Math.Cos(omegaD * dt);
            double sin = Math.Sin(omegaD * dt);
            double a = x0;
            double b = (v0 + zeta * omega * x0) / omegaD;
            x = decay * (a * cos + b * sin);
            v = decay * ((-zeta * omega * a + omegaD * b) * cos
                       + (-zeta * omega * b - omegaD * a) * sin);
        }
        else
        {
            double root = Math.Sqrt(zeta * zeta - 1.0);
            double r1 = -omega * (zeta - root);
            double r2 = -omega * (zeta + root);
            double c2 = (v0 - r1 * x0) / (r2 - r1);
            double c1 = x0 - c2;
            double e1 = Math.Exp(r1 * dt);
            double e2 = Math.Exp(r2 * dt);
            x = c1 * e1 + c2 * e2;
            v = c1 * r1 * e1 + c2 * r2 * e2;
        }

        if (Math.Abs(x) <= positionEpsilon && Math.Abs(v) <= velocityEpsilon)
            return new SpringState(target, 0.0, true);

        return new SpringState(target + x, v, false);
    }

    /// <summary>Apple WWDC 2018 exponential-decay momentum projection (px/s -> projected px).</summary>
    public static double ProjectMomentum(double velocityPxPerSec, double decelerationRate = 0.996)
        => (velocityPxPerSec / 1000.0) * decelerationRate / (1.0 - decelerationRate);

    /// <summary>Apple progressive boundary rubber-banding.</summary>
    public static double RubberBand(double overshoot, double dimension, double constant = 0.55)
        => (overshoot * dimension * constant) / (dimension + constant * Math.Abs(overshoot));

    /// <summary>
    /// Volume-conserving hydrodynamic squash &amp; stretch for a moving Liquid Glass droplet.
    /// Returns (majorScale, minorScale) where majorScale expands along velocity and minorScale subtly compresses.
    /// </summary>
    public static (double MajorScale, double MinorScale) ComputeHydrodynamicDeformation(
        double velocityPxPerSec,
        double maxStretch = 0.085,
        double velocityScale = 2400.0)
    {
        double speed = Math.Abs(velocityPxPerSec);
        if (speed < 12.0 || maxStretch <= 0.0 || velocityScale <= 0.0)
            return (1.0, 1.0);

        // Smooth hyperbolic saturation (tanh) so gentle slides flex softly and fast flicks cap cleanly
        double stretch = maxStretch * Math.Tanh(speed / velocityScale);
        double major = 1.0 + stretch;
        double minor = 1.0 / (1.0 + stretch * 0.58);
        return (major, minor);
    }
}
