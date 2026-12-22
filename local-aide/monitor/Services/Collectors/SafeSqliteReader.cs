using System;
using System.IO;
using Microsoft.Data.Sqlite;

namespace LocalAideMonitor.Services.Collectors;

public static class SafeSqliteReader
{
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
        if (string.IsNullOrWhiteSpace(dbPath) || !File.Exists(dbPath))
            return default;

        var info = new FileInfo(dbPath);
        if (info.Length <= 0 || info.Length > maxBytes)
            return default;

        string tempDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "LocalAideMonitor",
            "db-snap",
            Guid.NewGuid().ToString("N"));

        try
        {
            Directory.CreateDirectory(tempDir);
            string snapDb = Path.Combine(tempDir, Path.GetFileName(dbPath));
            CopyShared(dbPath, snapDb);

            string wal = dbPath + "-wal";
            if (File.Exists(wal)) CopyShared(wal, snapDb + "-wal");

            string shm = dbPath + "-shm";
            if (File.Exists(shm)) CopyShared(shm, snapDb + "-shm");

            var csb = new SqliteConnectionStringBuilder
            {
                DataSource = snapDb,
                Mode = SqliteOpenMode.ReadOnly,
                Pooling = false
            };

            using var conn = new SqliteConnection(csb.ToString());
            conn.Open();
            using (var pragma = conn.CreateCommand())
            {
                pragma.CommandText = "PRAGMA query_only = ON;";
                pragma.ExecuteNonQuery();
            }

            return query(conn);
        }
        finally
        {
            try
            {
                if (Directory.Exists(tempDir))
                    Directory.Delete(tempDir, recursive: true);
            }
            catch
            {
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
