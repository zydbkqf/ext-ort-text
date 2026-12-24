<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * Rule-based text head (Completer). Loads its own dictionary or model asset.
 */
final class Completer
{
    /**
     * @param array<string, mixed> $config
     */
    public function load(array $config): void
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    public function isLoaded(): bool
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    public function unload(): void
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<int, array<string, mixed>>
     */
    public function complete(string $prefix, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
