using System;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class GitHubView : UserControl
{
    public event Action? RefreshRequested;

    private GitHubAuthService? _authService;
    private GitHubAuthState? _cachedAuthState;
    private GitHubSnapshot _lastSnap = GitHubSnapshot.Empty;
    private TimeWindow _lastWindow = TimeWindow.Days7;
    private CloudDashboardSnapshot? _lastCloudSnap;
    private bool _authCheckStarted;
    private bool _authActionBusy;
    private bool _localSignedOut;
    private CancellationTokenSource? _deviceFlowCts;
    private string _activeDeviceVerificationUrl = "https://github.com/login/device";
    private string _activeDeviceUserCode = "";

    public GitHubView()
    {
        InitializeComponent();
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            if (!_authCheckStarted)
            {
                _authCheckStarted = true;
                _ = RefreshAuthStateAsync();
            }
        };
        Unloaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            CancelDeviceFlowInternal();
        };
    }

    public void ConfigureAuth(GitHubAuthService authService)
    {
        _authService = authService ?? throw new ArgumentNullException(nameof(authService));
        _localSignedOut = false;
        _ = RefreshAuthStateAsync();
    }

    public void SetAuthStateForPreview(GitHubAuthState? state)
    {
        _cachedAuthState = state;
        _authCheckStarted = true;
        _localSignedOut = state != null && !state.IsAuthenticated;
        Render(_lastSnap, _lastWindow, _lastCloudSnap);
    }

    private GitHubAuthService? ResolveAuthService() => _authService ?? App.Instance?.GitHubAuth;

    private void OnThemeChanged(AppAppearance _) => Render(_lastSnap, _lastWindow, _lastCloudSnap);

    private void RefreshGitHub_Click(object sender, RoutedEventArgs e) => RefreshRequested?.Invoke();

    private async Task RefreshAuthStateAsync()
    {
        var auth = ResolveAuthService();
        if (auth == null) return;
        try
        {
            var state = await Task.Run(() => auth.GetAuthState());
            await Dispatcher.InvokeAsync(() =>
            {
                _cachedAuthState = state;
                Render(_lastSnap, _lastWindow, _lastCloudSnap);
            });
        }
        catch { }
    }

    public void Render(GitHubSnapshot snap, TimeWindow window, CloudDashboardSnapshot? cloudSnap = null)
    {
        _lastSnap = snap;
        _lastWindow = window;
        _lastCloudSnap = cloudSnap;

        var authState = _cachedAuthState;
        bool hasSnapLogin = !string.IsNullOrWhiteSpace(snap.AccountLogin);
        bool isSignedIn;
        if (_localSignedOut)
        {
            isSignedIn = false;
        }
        else if (authState != null)
        {
            isSignedIn = authState.IsAuthenticated || (hasSnapLogin && string.IsNullOrWhiteSpace(snap.Error));
        }
        else
        {
            isSignedIn = hasSnapLogin && string.IsNullOrWhiteSpace(snap.Error);
        }

        string effectiveLogin = !string.IsNullOrWhiteSpace(snap.AccountLogin)
            ? snap.AccountLogin
            : (authState?.Login ?? "");

        if (isSignedIn)
        {
            GitHubSignInCard.Visibility = Visibility.Collapsed;
            SignOutGitHubButton.Visibility = Visibility.Visible;
            GhAccountText.Text = string.IsNullOrWhiteSpace(effectiveLogin) ? "Signed in" : $"@{effectiveLogin}";

            string sourceLabel = (authState?.Mode ?? GitHubAuthMode.GhCli) switch
            {
                GitHubAuthMode.PersonalAccessToken => "DPAPI PAT",
                GitHubAuthMode.DeviceFlow => "Device Flow",
                GitHubAuthMode.GhCli => "gh CLI",
                _ => ""
            };
            if (!string.IsNullOrWhiteSpace(sourceLabel))
            {
                GhAuthSourceText.Text = sourceLabel;
                GhAuthSourcePill.Visibility = Visibility.Visible;
            }
            else
            {
                GhAuthSourcePill.Visibility = Visibility.Collapsed;
            }

            if (!string.IsNullOrWhiteSpace(snap.Error))
            {
                GhStatusPill.Background = (Brush)FindResource("TintWarningBg");
                GhStatusBadge.Foreground = (Brush)FindResource("SignalWarning");
                GhStatusBadge.Text = snap.IsFromCache ? "◐ Cached" : "! Offline";
                GhSyncMetaText.Text = snap.Error;
            }
            else if (snap.LastRefreshedUtc == DateTimeOffset.MinValue)
            {
                GhStatusPill.Background = (Brush)FindResource("SurfaceControl");
                GhStatusBadge.Foreground = (Brush)FindResource("TextSecondary");
                GhStatusBadge.Text = "○ Syncing";
                GhSyncMetaText.Text = "Querying GitHub API...";
            }
            else
            {
                GhStatusPill.Background = (Brush)FindResource("TintLocalBg");
                GhStatusBadge.Foreground = (Brush)FindResource("SignalLocal");
                GhStatusBadge.Text = "✓ Live";
                GhSyncMetaText.Text = $"Updated {Formatters.FormatTimeAgo(snap.LastRefreshedUtc, DateTimeOffset.UtcNow)}";
            }
        }
        else
        {
            GitHubSignInCard.Visibility = Visibility.Visible;
            SignOutGitHubButton.Visibility = Visibility.Collapsed;
            GhAuthSourcePill.Visibility = Visibility.Collapsed;

            GhStatusPill.Background = (Brush)FindResource("SurfaceControl");
            GhStatusBadge.Foreground = (Brush)FindResource("TextSecondary");
            GhStatusBadge.Text = "○ Signed Out";
            GhAccountText.Text = "Not signed in";
            GhSyncMetaText.Text = !string.IsNullOrWhiteSpace(snap.Error) && !_localSignedOut
                ? snap.Error
                : "Sign in below to sync live commits, PRs & 52-week calendar";

            bool ghAvail = authState?.GhCliAvailable ?? true;
            GhCliSignInButton.IsEnabled = !_authActionBusy && ghAvail;
            GhCliSignInButton.ToolTip = ghAvail
                ? "Launch 1-click GitHub CLI web login (gh auth login --web)"
                : "GitHub CLI (gh.exe) not found in PATH — sign in with a DPAPI Personal Access Token below";

            bool deviceConfigured = authState?.DeviceFlowConfigured == true;
            DeviceFlowSignInButton.Visibility = deviceConfigured ? Visibility.Visible : Visibility.Collapsed;
            DeviceFlowSignInButton.IsEnabled = !_authActionBusy && deviceConfigured;
            SavePatSignInButton.IsEnabled = !_authActionBusy;
        }

        var w = snap.ByWindow[window];
        KpiPushes.Text = w.Pushes.ToString("N0");
        KpiCommits.Text = w.Commits.ToString("N0");
        KpiPrsOpened.Text = w.PrsOpened.ToString("N0");
        KpiPrsMerged.Text = w.PrsMerged.ToString("N0");
        double mergeRate = Math.Clamp(w.PrsOpened > 0 ? w.PrsMerged * 100.0 / w.PrsOpened : (w.PrsMerged > 0 ? 100.0 : 0.0), 0.0, 100.0);
        KpiMergeRate.Text = $"{mergeRate.ToString("0.#", CultureInfo.InvariantCulture)}% merge ratio";

        ContributionCalendar.Update(snap.CalendarDays, snap.TotalYearContributions);

        CadenceChart.SetGitHubCadence(
            "DAILY COMMITS & PR ACTIVITY",
            w.DailyCadence,
            $"{w.DailyCadence.Count}d window · hover bars for details");

        var aiProjects = cloudSnap?.ByWindow[window].TopProjects ?? Array.Empty<LeaderboardEntry>();
        RenderRepos(w, aiProjects);
        RenderFeed(snap);

        // Bottom GitHub Annual & Streak Summary Strip
        KpiYearContribs.Text = snap.TotalYearContributions.ToString("N0");
        var activeDates = snap.CalendarDays.Where(d => d.Count > 0).Select(d => d.Date).ToList();
        KpiActiveGhDays.Text = activeDates.Count.ToString("N0");
        var (curGh, bestGh) = UsageAggregator.ComputeStreaks(activeDates, DateOnly.FromDateTime(DateTime.Today));
        KpiGhStreak.Text = $"{curGh} day{(curGh == 1 ? "" : "s")}";
        KpiGhBestStreak.Text = $"Best: {bestGh} day{(bestGh == 1 ? "" : "s")}";
        int openPrs = snap.RecentPrs.Count(p => string.Equals(p.State, "OPEN", StringComparison.OrdinalIgnoreCase));
        KpiOpenPrs.Text = openPrs.ToString("N0");
    }

    private async void SignOutGitHub_Click(object sender, RoutedEventArgs e)
    {
        if (_authActionBusy) return;
        CancelDeviceFlowInternal();

        var auth = ResolveAuthService();
        _authActionBusy = true;
        SignOutGitHubButton.IsEnabled = false;
        try
        {
            if (auth != null)
            {
                await auth.SignOutAsync();
                _cachedAuthState = await Task.Run(() => auth.GetAuthState());
            }
            _localSignedOut = true;
            PatPasswordBox.Clear();
            string note = _cachedAuthState?.Mode == GitHubAuthMode.GhCli
                ? "Signed out of Oflo DPAPI credentials (note: local gh CLI session remains active on this PC — run 'gh auth logout' to disconnect gh)."
                : "Signed out of GitHub.";
            ShowSignInStatus(note, isError: false);
            Render(_lastSnap, _lastWindow, _lastCloudSnap);
        }
        catch (Exception ex)
        {
            ShowSignInStatus($"Sign out error: {ex.Message}", isError: true);
        }
        finally
        {
            _authActionBusy = false;
            SignOutGitHubButton.IsEnabled = true;
        }
    }

    private async void SavePatSignIn_Click(object sender, RoutedEventArgs e)
    {
        if (_authActionBusy) return;
        string rawPat = (PatPasswordBox.Password ?? "").Trim();
        if (string.IsNullOrWhiteSpace(rawPat))
        {
            ShowSignInStatus("Enter a GitHub Personal Access Token before signing in.", isError: true);
            return;
        }

        var auth = ResolveAuthService();
        if (auth == null)
        {
            ShowSignInStatus("GitHub auth service is unavailable.", isError: true);
            return;
        }

        _authActionBusy = true;
        SetSignInButtonsEnabled(false);
        ShowSignInStatus("Verifying token against GitHub API...", isError: false);
        try
        {
            var (ok, login, message) = await auth.SignInWithPatAsync(rawPat);
            if (!ok)
            {
                ShowSignInStatus(message, isError: true);
                return;
            }

            PatPasswordBox.Clear();
            _localSignedOut = false;
            _cachedAuthState = await Task.Run(() => auth.GetAuthState());
            ShowSignInStatus(message, isError: false);
            Render(_lastSnap with { AccountLogin = login, Error = null }, _lastWindow, _lastCloudSnap);
            RefreshRequested?.Invoke();
        }
        catch (Exception ex)
        {
            ShowSignInStatus($"Token verification failed: {ex.Message}", isError: true);
        }
        finally
        {
            _authActionBusy = false;
            SetSignInButtonsEnabled(true);
        }
    }

    private async void GhCliSignIn_Click(object sender, RoutedEventArgs e)
    {
        if (_authActionBusy) return;
        var auth = ResolveAuthService();
        if (auth == null)
        {
            ShowSignInStatus("GitHub auth service is unavailable.", isError: true);
            return;
        }

        _authActionBusy = true;
        SetSignInButtonsEnabled(false);
        ShowSignInStatus("Launching gh auth login --web in browser...", isError: false);
        try
        {
            var (ok, login, message) = await auth.StartGhCliWebLoginAsync();
            if (!ok)
            {
                ShowSignInStatus(message, isError: true);
                return;
            }

            _localSignedOut = false;
            _cachedAuthState = await Task.Run(() => auth.GetAuthState());
            ShowSignInStatus(message, isError: false);
            Render(_lastSnap with { AccountLogin = login, Error = null }, _lastWindow, _lastCloudSnap);
            RefreshRequested?.Invoke();
        }
        catch (Exception ex)
        {
            ShowSignInStatus($"gh CLI sign-in failed: {ex.Message}", isError: true);
        }
        finally
        {
            _authActionBusy = false;
            SetSignInButtonsEnabled(true);
        }
    }

    private async void DeviceFlowSignIn_Click(object sender, RoutedEventArgs e)
    {
        if (_authActionBusy) return;
        var auth = ResolveAuthService();
        if (auth == null)
        {
            ShowSignInStatus("GitHub auth service is unavailable.", isError: true);
            return;
        }

        CancelDeviceFlowInternal();
        _authActionBusy = true;
        SetSignInButtonsEnabled(false);
        ShowSignInStatus("Requesting GitHub OAuth Device Flow code...", isError: false);

        try
        {
            var start = await auth.StartDeviceFlowAsync();
            if (!start.Ok)
            {
                ShowSignInStatus(start.Error, isError: true);
                _authActionBusy = false;
                SetSignInButtonsEnabled(true);
                return;
            }

            _activeDeviceUserCode = start.UserCode;
            _activeDeviceVerificationUrl = GitHubAuthService.IsAllowedDeviceVerificationUri(start.VerificationUri)
                ? start.VerificationUri
                : "https://github.com/login/device";

            DeviceFlowCodeText.Text = start.UserCode;
            DeviceFlowPollText.Text = $"Visit {_activeDeviceVerificationUrl} and enter {start.UserCode}...";
            DeviceFlowBanner.Visibility = Visibility.Visible;
            ShowSignInStatus("", isError: false);

            var cts = new CancellationTokenSource();
            _deviceFlowCts = cts;
            _ = PollDeviceFlowLoopAsync(auth, start, cts.Token);
        }
        catch (Exception ex)
        {
            ShowSignInStatus($"Device flow error: {ex.Message}", isError: true);
            _authActionBusy = false;
            SetSignInButtonsEnabled(true);
        }
    }

    private async Task PollDeviceFlowLoopAsync(GitHubAuthService auth, DeviceFlowStartResult start, CancellationToken ct)
    {
        int intervalSec = Math.Max(5, start.IntervalSeconds);
        var deadline = DateTimeOffset.UtcNow.AddSeconds(Math.Max(60, start.ExpiresInSeconds));
        try
        {
            while (!ct.IsCancellationRequested && DateTimeOffset.UtcNow < deadline)
            {
                await Task.Delay(TimeSpan.FromSeconds(intervalSec), ct);
                var poll = await auth.PollDeviceFlowOnceAsync(start.DeviceCode, ct);

                if (poll.Status == DeviceFlowPollStatus.Pending)
                    continue;

                if (poll.Status == DeviceFlowPollStatus.SlowDown)
                {
                    intervalSec += 5;
                    continue;
                }

                if (poll.Status == DeviceFlowPollStatus.Authorized)
                {
                    _localSignedOut = false;
                    _cachedAuthState = await Task.Run(() => auth.GetAuthState(), CancellationToken.None);
                    await Dispatcher.InvokeAsync(() =>
                    {
                        DeviceFlowBanner.Visibility = Visibility.Collapsed;
                        _authActionBusy = false;
                        SetSignInButtonsEnabled(true);
                        ShowSignInStatus($"Signed in as @{poll.Login} via GitHub Device Flow.", isError: false);
                        Render(_lastSnap with { AccountLogin = poll.Login, Error = null }, _lastWindow, _lastCloudSnap);
                        RefreshRequested?.Invoke();
                    });
                    return;
                }

                string err = string.IsNullOrWhiteSpace(poll.Error) ? poll.Status.ToString() : poll.Error;
                await Dispatcher.InvokeAsync(() =>
                {
                    DeviceFlowBanner.Visibility = Visibility.Collapsed;
                    _authActionBusy = false;
                    SetSignInButtonsEnabled(true);
                    ShowSignInStatus($"Device flow stopped: {err}", isError: true);
                });
                return;
            }

            if (!ct.IsCancellationRequested)
            {
                await Dispatcher.InvokeAsync(() =>
                {
                    DeviceFlowBanner.Visibility = Visibility.Collapsed;
                    _authActionBusy = false;
                    SetSignInButtonsEnabled(true);
                    ShowSignInStatus("GitHub device code expired. Click Sign In via Device Flow to retry.", isError: true);
                });
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception ex)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                DeviceFlowBanner.Visibility = Visibility.Collapsed;
                _authActionBusy = false;
                SetSignInButtonsEnabled(true);
                ShowSignInStatus($"Device flow error: {ex.Message}", isError: true);
            });
        }
    }

    private void CopyDeviceCode_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrWhiteSpace(_activeDeviceUserCode)) return;
        try
        {
            Clipboard.SetText(_activeDeviceUserCode);
            DeviceFlowPollText.Text = $"Copied {_activeDeviceUserCode} to clipboard — waiting for browser authorization...";
        }
        catch { }
    }

    private void OpenDeviceUrl_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string url = GitHubAuthService.IsAllowedDeviceVerificationUri(_activeDeviceVerificationUrl)
                ? _activeDeviceVerificationUrl
                : "https://github.com/login/device";
            Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
        }
        catch (Exception ex)
        {
            ShowSignInStatus($"Could not open browser: {ex.Message}", isError: true);
        }
    }

    private void CancelDeviceFlow_Click(object sender, RoutedEventArgs e)
    {
        CancelDeviceFlowInternal();
        DeviceFlowBanner.Visibility = Visibility.Collapsed;
        _authActionBusy = false;
        SetSignInButtonsEnabled(true);
        ShowSignInStatus("Device flow cancelled.", isError: false);
    }

    private void CancelDeviceFlowInternal()
    {
        try { _deviceFlowCts?.Cancel(); } catch { }
        try { _deviceFlowCts?.Dispose(); } catch { }
        _deviceFlowCts = null;
    }

    private void SetSignInButtonsEnabled(bool enabled)
    {
        bool ghAvail = _cachedAuthState?.GhCliAvailable ?? true;
        GhCliSignInButton.IsEnabled = enabled && ghAvail;
        DeviceFlowSignInButton.IsEnabled = enabled && (_cachedAuthState?.DeviceFlowConfigured == true);
        SavePatSignInButton.IsEnabled = enabled;
    }

    private void ShowSignInStatus(string message, bool isError)
    {
        if (string.IsNullOrWhiteSpace(message))
        {
            SignInStatusText.Text = "";
            SignInStatusText.Visibility = Visibility.Collapsed;
            return;
        }
        SignInStatusText.Text = message;
        SignInStatusText.Foreground = (Brush)FindResource(isError ? "SignalDanger" : "SignalLocal");
        SignInStatusText.Visibility = Visibility.Visible;
    }

    public static bool NamesMatchProject(string repoNameWithOwner, string projectName)
    {
        if (string.IsNullOrWhiteSpace(repoNameWithOwner) || string.IsNullOrWhiteSpace(projectName)) return false;
        string repo = repoNameWithOwner.Contains('/') ? repoNameWithOwner[(repoNameWithOwner.IndexOf('/') + 1)..] : repoNameWithOwner;
        string normRepo = NormalizeSlug(repo);
        string normProj = NormalizeSlug(projectName);
        if (string.IsNullOrEmpty(normRepo) || string.IsNullOrEmpty(normProj)) return false;
        return normRepo == normProj || normRepo.Contains(normProj) || normProj.Contains(normRepo);
    }

    private static string NormalizeSlug(string s)
    {
        var chars = s.ToLowerInvariant().Where(char.IsLetterOrDigit).ToArray();
        string cleaned = new string(chars);
        if (cleaned.EndsWith("repo", StringComparison.Ordinal) && cleaned.Length > 4)
            cleaned = cleaned[..^4];
        return cleaned;
    }

    private void RenderRepos(GitHubWindowStats w, System.Collections.Generic.IReadOnlyList<LeaderboardEntry> aiProjects)
    {
        ReposPanel.Children.Clear();
        if (w.TopRepos.Count == 0)
        {
            ReposPanel.Children.Add(new TextBlock { Text = "No repository activity recorded in this window.", Style = (Style)FindResource("TypeCallout") });
            return;
        }

        int maxCommits = Math.Max(1, w.TopRepos.Max(r => r.Commits + r.PrsOpened + r.Pushes));
        foreach (var repo in w.TopRepos.Take(8))
        {
            var matchedProjects = aiProjects.Where(p => NamesMatchProject(repo.NameWithOwner, p.DisplayName)).ToList();
            var sp = new StackPanel { Margin = new Thickness(0, 0, 0, 9) };
            var dp = new DockPanel();
            var right = new TextBlock
            {
                Text = $"{repo.Commits} commits · {repo.PrsMerged}/{repo.PrsOpened} PR",
                Style = (Style)FindResource("TypeCallout"),
                FontWeight = FontWeights.SemiBold
            };
            DockPanel.SetDock(right, Dock.Right);
            dp.Children.Add(right);

            var leftSp = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            leftSp.Children.Add(new TextBlock
            {
                Text = repo.NameWithOwner,
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold,
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            if (matchedProjects.Count > 0)
            {
                long aiMain = matchedProjects.Sum(p => p.MainTokens);
                int aiReqs = matchedProjects.Sum(p => p.RequestCount);
                bool hasCursor = matchedProjects.Any(p => p.PrimaryTool == AiTool.Cursor);
                string tagText = aiMain > 0
                    ? (hasCursor ? $"Cursor+AI {Formatters.FormatCount(aiMain)}" : $"AI {Formatters.FormatCount(aiMain)}")
                    : $"Cursor {aiReqs:N0} ops";
                leftSp.Children.Add(new TextBlock
                {
                    Text = $"· {tagText}",
                    Style = (Style)FindResource("TypeCaption"),
                    Foreground = (Brush)FindResource("TextTertiary"),
                    Margin = new Thickness(7, 0, 0, 0),
                    VerticalAlignment = VerticalAlignment.Center
                });
            }
            dp.Children.Add(leftSp);
            sp.Children.Add(dp);

            var track = new Border { Height = 7, CornerRadius = new CornerRadius(3.5), Background = (Brush)FindResource("SurfaceControl"), Margin = new Thickness(0, 5, 0, 0), ClipToBounds = true };
            double repoRatio = maxCommits > 0 ? Math.Clamp((double)(repo.Commits + repo.PrsOpened + repo.Pushes) / maxCommits, 0.04, 1.0) : 0.04;
            var repoGrid = new Grid();
            repoGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(repoRatio, GridUnitType.Star) });
            repoGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(Math.Max(0.0001, 1.0 - repoRatio), GridUnitType.Star) });
            var repoFill = new Border
            {
                Height = 7,
                CornerRadius = new CornerRadius(3.5),
                Background = (Brush)FindResource("SignalGitHub")
            };
            Grid.SetColumn(repoFill, 0);
            repoGrid.Children.Add(repoFill);
            track.Child = repoGrid;
            sp.Children.Add(track);
            ReposPanel.Children.Add(sp);
        }
    }

    private void RenderFeed(GitHubSnapshot snap)
    {
        RecentFeedPanel.Children.Clear();
        var now = DateTimeOffset.UtcNow;

        foreach (var pr in snap.RecentPrs.Take(5))
        {
            string bgKey = pr.State == "MERGED" ? "TintLocalBg" : (pr.State == "OPEN" ? "TintBlueBg" : "SurfaceControl");
            string fgKey = pr.State == "MERGED" ? "SignalLocal" : (pr.State == "OPEN" ? "AccentPrimary" : "TextSecondary");
            AddFeedRow(pr.State, bgKey, fgKey, $"#{pr.Number} {pr.Title}", $"{pr.RepoName} · {Formatters.FormatTimeAgo(pr.CreatedUtc, now)}");
        }

        foreach (var push in snap.RecentPushes.Take(5))
        {
            AddFeedRow("PUSH", "TintPurpleBg", "SignalGitHub", $"{push.HeadMessage}", $"{push.RepoName} ({push.Branch}, {push.CommitCount}c) · {Formatters.FormatTimeAgo(push.TimestampUtc, now)}");
        }

        if (RecentFeedPanel.Children.Count == 0)
            RecentFeedPanel.Children.Add(new TextBlock { Text = "No recent pushes or pull requests returned.", Style = (Style)FindResource("TypeCallout") });
    }

    private void AddFeedRow(string badgeText, string bgKey, string fgKey, string title, string sub)
    {
        _ = bgKey;
        var row = new Grid { Margin = new Thickness(0, 0, 0, 8) };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(68) });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var statusRow = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            VerticalAlignment = VerticalAlignment.Top,
            Margin = new Thickness(0, 4, 8, 0)
        };
        statusRow.Children.Add(new System.Windows.Shapes.Ellipse
        {
            Width = 5.5,
            Height = 5.5,
            Fill = (Brush)FindResource(fgKey),
            Margin = new Thickness(0, 0, 5, 0),
            VerticalAlignment = VerticalAlignment.Center
        });
        statusRow.Children.Add(new TextBlock
        {
            Text = badgeText.Length > 1 ? char.ToUpper(badgeText[0]) + badgeText[1..].ToLowerInvariant() : badgeText,
            Style = (Style)FindResource("TypeCaption"),
            Foreground = (Brush)FindResource("TextSecondary"),
            FontWeight = FontWeights.Medium
        });
        Grid.SetColumn(statusRow, 0);

        var sp = new StackPanel();
        sp.Children.Add(new TextBlock { Text = title, Style = (Style)FindResource("TypeBody"), TextTrimming = TextTrimming.CharacterEllipsis });
        sp.Children.Add(new TextBlock { Text = sub, Style = (Style)FindResource("TypeCaption"), TextTrimming = TextTrimming.CharacterEllipsis });
        Grid.SetColumn(sp, 1);

        row.Children.Add(statusRow);
        row.Children.Add(sp);
        RecentFeedPanel.Children.Add(row);
    }
}
