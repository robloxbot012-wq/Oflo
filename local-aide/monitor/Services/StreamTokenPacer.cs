using System;
using System.Text;

namespace LocalAideMonitor.Services;

/// <summary>
/// Continuous VSync-paced text smoother for streaming LLM output.
///
/// Turns bursty, jittery MoE/NVMe token arrivals (e.g. 40 ms / 250 ms / 70 ms gaps) into an
/// uninterrupted, silky-smooth continuous character glide across any monitor refresh rate
/// (60 / 120 / 144 / 240 Hz) and any model speed (2 tok/s to 400+ tok/s):
/// - First non-empty arrival flushes immediately (0 ms TTFT latency added).
/// - Sub-frame fractional accumulation (<see cref="_charCarry"/>) eliminates the 60 chars/sec
///   minimum floor that caused slow/medium streams to drain early and freeze between tokens.
/// - An adaptive jitter-buffer reservoir smoothly decelerates slightly as the buffer dips during
///   a slow token gap (shock absorber) and smoothly accelerates when excess backlog builds
///   (zero lag on 400+ tok/s streams), filtered with a C1-smooth velocity curve.
/// - <see cref="MarkCompleted"/> glides the final tail out smoothly over ~110 ms instead of
///   snapping it onto the screen in one abrupt dump.
/// - Never splits UTF-16 surrogate pairs.
/// </summary>
public sealed class StreamTokenPacer
{
    private readonly object _gate = new();
    private readonly StringBuilder _buffer = new(512);

    private bool _emittedFirst;
    private bool _hasArrivalRate;
    private bool _completed;

    private double _emaCharsPerMs = 0.04;      // ~40 chars/sec default until first real interval
    private double _displayCharsPerMs = 0.04;  // C1-smoothed output velocity
    private double _emaGapMs = 60.0;           // smoothed inter-arrival interval
    private double _emaJitterMs = 25.0;        // smoothed arrival jitter |dt - emaGap|
    private double _lastArrivalMs = -1;
    private double _lastTickMs = -1;
    private double _charCarry;

    /// <summary>Returns the number of buffered characters waiting to be rendered.</summary>
    public int BufferedLength
    {
        get
        {
            lock (_gate) return _buffer.Length;
        }
    }

    /// <summary>True once <see cref="MarkCompleted"/> has been called.</summary>
    public bool IsCompleted
    {
        get
        {
            lock (_gate) return _completed;
        }
    }

    /// <summary>
    /// Enqueues a newly arrived SSE chunk at monotonic timestamp <paramref name="nowMs"/>.
    /// Returns an immediate string ONLY for the very first non-empty chunk (0 ms TTFT),
    /// otherwise buffers it for continuous VSync-paced rendering.
    /// </summary>
    public string Enqueue(string? piece, double nowMs)
    {
        if (string.IsNullOrEmpty(piece)) return string.Empty;

        lock (_gate)
        {
            if (!_emittedFirst)
            {
                _emittedFirst = true;
                _lastArrivalMs = nowMs;
                _lastTickMs = nowMs;
                return piece;
            }

            double dt = _lastArrivalMs >= 0 ? Math.Clamp(nowMs - _lastArrivalMs, 1.0, 2500.0) : 50.0;
            _lastArrivalMs = nowMs;
            double instantRate = piece.Length / dt;

            if (!_hasArrivalRate)
            {
                _hasArrivalRate = true;
                _emaCharsPerMs = Math.Clamp(instantRate, 0.004, 4.0);
                _displayCharsPerMs = _emaCharsPerMs;
                _emaGapMs = Math.Clamp(dt, 10.0, 600.0);
                _emaJitterMs = Math.Clamp(dt * 0.25, 5.0, 200.0);
            }
            else
            {
                double jitterSample = Math.Abs(dt - _emaGapMs);
                _emaGapMs = _emaGapMs * 0.78 + Math.Clamp(dt, 4.0, 800.0) * 0.22;
                _emaJitterMs = _emaJitterMs * 0.78 + Math.Clamp(jitterSample, 0.0, 400.0) * 0.22;
                _emaCharsPerMs = _emaCharsPerMs * 0.80 + Math.Clamp(instantRate, 0.003, 5.0) * 0.20;
            }

            _buffer.Append(piece);
            return string.Empty;
        }
    }

    /// <summary>
    /// Signals that the upstream SSE stream completed normally so the pacer glides any
    /// remaining buffered tail smoothly to completion over ~110 ms instead of snapping.
    /// </summary>
    public void MarkCompleted()
    {
        lock (_gate)
        {
            _completed = true;
        }
    }

    /// <summary>
    /// Advances the pacer to monotonic timestamp <paramref name="nowMs"/> (called on every
    /// VSync frame via <c>CompositionTarget.Rendering</c>) and returns the next smoothly paced
    /// chunk (possibly empty when sub-frame fractional carry is still accumulating).
    /// </summary>
    public string DequeueFrame(double nowMs)
    {
        lock (_gate)
        {
            int avail = _buffer.Length;
            double dt = _lastTickMs >= 0 ? Math.Clamp(nowMs - _lastTickMs, 1.0, 64.0) : 16.0;
            _lastTickMs = nowMs;

            if (avail == 0)
            {
                // Preserve gentle fractional phase (up to 0.65 char) so the very next arrival
                // resumes flowing smoothly without an extra dead frame.
                _charCarry = Math.Min(_charCarry, 0.65);
                return string.Empty;
            }

            double targetRate;
            if (_completed)
            {
                // Smooth finish glide (~110 ms tail drain) without sudden dumping
                double finishRate = Math.Max(avail / 110.0, 0.05);
                targetRate = Math.Max(_displayCharsPerMs * 1.25, finishRate);
            }
            else
            {
                // Elastic jitter-buffer reservoir: holds just enough cushion to bridge
                // inter-token gaps continuously while capping latency on fast streams.
                double cushionMs = Math.Clamp(_emaGapMs * 1.15 + _emaJitterMs * 0.75, 45.0, 280.0);
                double targetReserve = Math.Clamp(_emaCharsPerMs * cushionMs, 2.0, 48.0);

                if (avail <= targetReserve)
                {
                    // Gently glide slower as reservoir dips instead of hitting empty and freezing
                    double fill = avail / targetReserve; // 0..1
                    targetRate = _emaCharsPerMs * (0.25 + 0.75 * fill);
                }
                else
                {
                    // Smooth proportional catch-up so bursts & 400+ tok/s streams never lag behind
                    double excess = avail - targetReserve;
                    targetRate = _emaCharsPerMs + excess / 100.0;
                }

                targetRate = Math.Max(targetRate, 0.004); // >= ~4 chars/sec anti-stall floor
            }

            // C1-smooth exponential velocity filter (~45 ms time constant) eliminates abrupt speed jumps
            double velAlpha = 1.0 - Math.Exp(-dt / 45.0);
            _displayCharsPerMs += (targetRate - _displayCharsPerMs) * velAlpha;

            _charCarry += _displayCharsPerMs * dt;
            int take = (int)Math.Floor(_charCarry);
            if (take <= 0)
                return string.Empty;

            _charCarry = Math.Max(0.0, _charCarry - take);
            if (take > avail)
            {
                take = avail;
                _charCarry = 0.0;
            }

            // Never split a UTF-16 high/low surrogate pair across frames
            if (take < avail && char.IsHighSurrogate(_buffer[take - 1]))
            {
                if (take + 1 <= avail)
                {
                    take += 1;
                }
                else if (take > 1)
                {
                    take -= 1;
                }
            }

            string chunk = _buffer.ToString(0, take);
            _buffer.Remove(0, take);
            return chunk;
        }
    }

    /// <summary>Immediately drains all remaining buffered text (called on cancel/error/final safety flush).</summary>
    public string DrainAll()
    {
        lock (_gate)
        {
            if (_buffer.Length == 0) return string.Empty;
            string rest = _buffer.ToString();
            _buffer.Clear();
            _charCarry = 0;
            return rest;
        }
    }
}
