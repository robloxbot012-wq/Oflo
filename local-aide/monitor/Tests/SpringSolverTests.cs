using System;
using LocalAideMonitor.Motion;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class SpringSolverTests
{
    [Theory]
    [InlineData(1.0 / 60.0)]
    [InlineData(1.0 / 120.0)]
    [InlineData(1.0 / 240.0)]
    public void CriticallyDamped_ZeroOvershoot_AcrossRefreshRates(double dt)
    {
        double pos = 0.0;
        double vel = 0.0;
        double target = 100.0;
        double maxPos = pos;
        bool settled = false;

        for (int i = 0; i < 600; i++)
        {
            var next = SpringSolver.Step(pos, vel, target, dt, SpringSpec.UiDefault);
            pos = next.Position;
            vel = next.Velocity;
            if (pos > maxPos) maxPos = pos;
            if (next.IsSettled) { settled = true; break; }
        }

        Assert.True(settled);
        Assert.Equal(target, pos, 4);
        Assert.True(maxPos <= target + 1e-4, $"Expected zero overshoot, got maxPos={maxPos}");
    }

    [Fact]
    public void UnderDampedMomentum_OvershootsAndSettlesCleanly()
    {
        double pos = 0.0;
        double vel = 1200.0;
        double target = 100.0;
        double maxPos = pos;
        bool settled = false;
        double dt = 1.0 / 120.0;

        for (int i = 0; i < 600; i++)
        {
            var next = SpringSolver.Step(pos, vel, target, dt, SpringSpec.MomentumSnap);
            pos = next.Position;
            vel = next.Velocity;
            if (pos > maxPos) maxPos = pos;
            if (next.IsSettled) { settled = true; break; }
        }

        Assert.True(settled);
        Assert.True(maxPos > target, "Momentum spring with high initial velocity should overshoot slightly");
        Assert.Equal(target, pos, 4);
    }

    [Fact]
    public void MidFlightRetarget_PreservesVelocityAndPositionContinuity()
    {
        double pos = 0.0;
        double vel = 0.0;
        double dt = 1.0 / 120.0;

        // Advance ~80ms toward 200
        for (int i = 0; i < 10; i++)
        {
            var next = SpringSolver.Step(pos, vel, 200.0, dt, SpringSpec.UiDefault);
            pos = next.Position;
            vel = next.Velocity;
        }

        Assert.True(pos > 0.0 && pos < 200.0);
        Assert.True(vel > 0.0);

        // Interrupt and retarget back to 0 without resetting vel
        var firstReversedStep = SpringSolver.Step(pos, vel, 0.0, 0.0001, SpringSpec.UiDefault);
        Assert.InRange(firstReversedStep.Position, pos - 0.5, pos + 0.5);
        Assert.True(firstReversedStep.Velocity > 0.0, "Velocity should carry continuously through reversal rather than hard-cutting");
    }

    [Fact]
    public void ScaleEpsilon_AllowsFineScaleConvergence()
    {
        double pos = 0.97;
        double vel = 0.0;
        var next = SpringSolver.Step(pos, vel, 1.0, 1.0 / 120.0, SpringSpec.PressFeedback, positionEpsilon: 0.0005, velocityEpsilon: 0.005);
        Assert.False(next.IsSettled);
        Assert.InRange(next.Position, 0.97, 1.0);
    }

    [Fact]
    public void ProjectMomentum_And_RubberBand_BehaveAsExpected()
    {
        double proj = SpringSolver.ProjectMomentum(1000.0, 0.996);
        Assert.InRange(proj, 240.0, 255.0);

        double rbSmall = SpringSolver.RubberBand(20.0, 400.0);
        double rbLarge = SpringSolver.RubberBand(2000.0, 400.0);
        Assert.True(rbSmall < 20.0);
        Assert.True(rbLarge < 400.0);
        Assert.True(rbLarge > rbSmall);
    }

    [Fact]
    public void LiquidGlassSpring_GlidesFluidsQuicklyAndSettlesCleanly()
    {
        double pos = 0.0;
        double vel = 0.0;
        double target = 160.0;
        double maxPos = pos;
        bool settled = false;
        double dt = 1.0 / 120.0;
        int stepsTo90Pct = -1;

        for (int i = 0; i < 400; i++)
        {
            var next = SpringSolver.Step(pos, vel, target, dt, SpringSpec.LiquidGlass);
            pos = next.Position;
            vel = next.Velocity;
            if (pos > maxPos) maxPos = pos;
            if (stepsTo90Pct < 0 && pos >= target * 0.90) stepsTo90Pct = i + 1;
            if (next.IsSettled) { settled = true; break; }
        }

        Assert.True(settled);
        Assert.True(stepsTo90Pct > 0 && stepsTo90Pct <= 24, $"Expected Liquid Glass to cross 90% within 200ms, took {stepsTo90Pct * dt * 1000:0.0}ms");
        Assert.InRange(maxPos, target, target * 1.05);
        Assert.Equal(target, pos, 4);
    }

    [Fact]
    public void HydrodynamicDeformation_ConservesVolumeAndCapsCleanly()
    {
        var rest = SpringSolver.ComputeHydrodynamicDeformation(0.0);
        Assert.Equal(1.0, rest.MajorScale, 5);
        Assert.Equal(1.0, rest.MinorScale, 5);

        var mid = SpringSolver.ComputeHydrodynamicDeformation(1200.0);
        Assert.True(mid.MajorScale > 1.02 && mid.MajorScale < 1.085);
        Assert.True(mid.MinorScale < 1.0 && mid.MinorScale > 0.94);

        var extreme = SpringSolver.ComputeHydrodynamicDeformation(50000.0);
        Assert.InRange(extreme.MajorScale, 1.08, 1.086);
        Assert.True(extreme.MinorScale < 1.0);
    }

    [Fact]
    public void SpringClock_ClampFrameDelta_PreventsHeavySlideStallFromTeleportingPill()
    {
        // Even if switching to a content-heavy slide stalls the UI thread for 250ms before Frame 1,
        // Frame 1 steps by FirstFrameStepSeconds and subsequent frames clamp to MaxFrameStepSeconds.
        double firstDt = SpringClock.ClampFrameDelta(0.250, isFirstFrameAfterHook: true);
        double stalledDt = SpringClock.ClampFrameDelta(0.250, isFirstFrameAfterHook: false);

        Assert.Equal(SpringClock.FirstFrameStepSeconds, firstDt, 6);
        Assert.Equal(SpringClock.MaxFrameStepSeconds, stalledDt, 6);

        var frame1 = SpringSolver.Step(0.0, 0.0, 160.0, firstDt, SpringSpec.LiquidGlass);
        Assert.False(frame1.IsSettled);
        Assert.True(frame1.Position < 25.0, $"Frame 1 should launch smoothly rather than teleporting, got {frame1.Position:0.0}px");

        var frame2 = SpringSolver.Step(frame1.Position, frame1.Velocity, 160.0, stalledDt, SpringSpec.LiquidGlass);
        Assert.False(frame2.IsSettled);
        Assert.True(frame2.Position < 75.0, $"Frame 2 after a layout stall should stay mid-glide, got {frame2.Position:0.0}px");
    }
}
