using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using Microsoft.Data.Sqlite;

namespace LocalAideMonitor.Services.Collectors;

public static class SafeSqliteReader
{
    private static readonly TimeSpan StaleSnapshotAge = TimeSpan.FromMinutes(5);
    private static readonly string SnapRootDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "LocalAideMonitor",
        "db-snap");

    private static int _staleSweepStarted;

    public static void WithSnapshotConnection(
        string dbPath,
        Action<SqliteConnection> query,
        long maxBytes = 64L * 1024 * 1024)
    {
        ReadWithSnapshot<bool>(dbPath, conn =>
        {
            query(conn);
            return true;
        }, maxBytes);
    }

    public static T? ReadWithSnapshot<T>(
        string dbPath,
        Func<SqliteConnection, T> query,
        long maxBytes = 64L * 1024 * 1024)
    {
        EnsureStaleSnapshotsSwept();

        if (string.IsNullOrWhiteSpace(dbPath) || !File.Exists(dbPath))
            return default;

        var info = new FileInfo(dbPath);
        if (info.Length <= 0 || info.Length > maxBytes)
            return default;

        try
        {
            return ExecuteReadOnly(dbPath, query, defaultTimeoutSec: 1);
        }
        catch (SqliteException ex) when (IsBusyOrLockedFallback(ex))
        {
            Trace.WriteLine($"[SafeSqliteReader] Direct read hit SQLite code {ex.SqliteErrorCode} on '{dbPath}'; falling back to snapshot copy.");
        }
        catch (IOException ex)
        {
            Trace.WriteLine($"[SafeSqliteReader] Direct read hit IOException on '{dbPath}': {ex.Message}; falling back to snapshot copy.");
        }

        string tempDir = Path.Combine(SnapRootDir, Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(tempDir);
            string snapDb = Path.Combine(tempDir, Path.GetFileName(dbPath));
            CopyShared(dbPath, snapDb);

            string wal = dbPath + "-wal";
            if (File.Exists(wal)) CopyShared(wal, snapDb + "-wal");

            string shm = dbPath + "-shm";
            if (File.Exists(shm)) CopyShared(shm, snapDb + "-shm");

            return ExecuteReadOnly(snapDb, query, defaultTimeoutSec: 5);
        }
        finally
        {
            DeleteDirectoryWithRetry(tempDir);
        }
    }

    private static T ExecuteReadOnly<T>(string dbPath, Func<SqliteConnection, T> query, int defaultTimeoutSec)
    {
        var csb = new SqliteConnectionStringBuilder
        {
            DataSource = dbPath,
            Mode = SqliteOpenMode.ReadOnly,
            Pooling = false,
            DefaultTimeout = defaultTimeoutSec
        };

        using var conn = new SqliteConnection(csb.ToString());
        conn.Open();
        using (var pragma = conn.CreateCommand())
        {
            pragma.CommandText = "PRAGMA query_only = ON; PRAGMA busy_timeout = 150;";
            pragma.ExecuteNonQuery();
        }

        return query(conn);
    }

    private static bool IsBusyOrLockedFallback(SqliteException ex)
    {
        // SQLITE_BUSY (5), SQLITE_LOCKED (6), SQLITE_READONLY (8, e.g. unrecovered WAL shm),
        // SQLITE_IOERR (10), SQLITE_CANTOPEN (14)
        return ex.SqliteErrorCode is 5 or 6 or 8 or 10 or 14;
    }

    private static void EnsureStaleSnapshotsSwept()
    {
        if (Interlocked.Exchange(ref _staleSweepStarted, 1) != 0)
            return;

        try
        {
            if (!Directory.Exists(SnapRootDir))
                return;

            DateTime cutoffUtc = DateTime.UtcNow - StaleSnapshotAge;
            foreach (string dir in Directory.EnumerateDirectories(SnapRootDir))
            {
                try
                {
                    if (Directory.GetLastWriteTimeUtc(dir) < cutoffUtc)
                        Directory.Delete(dir, recursive: true);
                }
                catch (Exception ex)
                {
                    Trace.WriteLine($"[SafeSqliteReader] Failed to sweep stale snapshot dir '{dir}': {ex.Message}");
                }
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[SafeSqliteReader] Failed to enumerate stale snapshot dirs in '{SnapRootDir}': {ex.Message}");
        }
    }

    private static void DeleteDirectoryWithRetry(string dirPath)
    {
        if (!Directory.Exists(dirPath))
            return;

        const int maxAttempts = 4;
        for (int attempt = 1; attempt <= maxAttempts; attempt++)
        {
            try
            {
                if (!Directory.Exists(dirPath))
                    return;
                Directory.Delete(dirPath, recursive: true);
                return;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                if (attempt == maxAttempts)
                {
                    Trace.WriteLine($"[SafeSqliteReader] Failed to delete snapshot dir '{dirPath}' after {maxAttempts} attempts: {ex.Message}");
                    return;
                }
                Thread.Sleep(25 * attempt);
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[SafeSqliteReader] Failed to delete snapshot dir '{dirPath}': {ex.Message}");
                return;
            }
        }
    }

    public static (long LastWriteTicksUtc, long LengthBytes) GetSignatureWithWal(string dbPath)
    {
        if (!File.Exists(dbPath)) return (0, 0);
        var mainInfo = new FileInfo(dbPath);
        long ticks = mainInfo.LastWriteTimeUtc.Ticks;
        long len = mainInfo.Length;

        string wal = dbPath + "-wal";
        if (File.Exists(wal))
        {
            var walInfo = new FileInfo(wal);
            ticks ^= walInfo.LastWriteTimeUtc.Ticks;
            len += walInfo.Length;
        }
        return (ticks, len);
    }

    private static void CopyShared(string src, string dst)
    {
        using var inStream = new FileStream(src, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var outStream = new FileStream(dst, FileMode.Create, FileAccess.Write, FileShare.None);
        inStream.CopyTo(outStream, 65536);
    }
}
