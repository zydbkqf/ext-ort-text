--TEST--
LanguageDetector (fastText lid.176) real fixture: detect top-1 language, detectSentences predicted/below-min-length statuses and provenance. SKIP if the .ftz weight is absent.
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!rm_assets_present('lid_fasttext')) die('skip fastText lid model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Text\LanguageDetector;

$assets = rm_verify('lid_fasttext');
if (!isset($assets['model'])) {
    echo "missing role=model\n";
    exit(1);
}

$lid = new LanguageDetector();
$lid->load(['model' => $assets['model'], 'minLength' => 5]);

// detect() returns a top-1 result for an English sentence.
$detected = $lid->detect('The quick brown fox jumps over the lazy dog near the river bank.');
$detectOk = isset($detected['results'][0]['code'], $detected['results'][0]['score'])
    && $detected['results'][0]['code'] === 'en'
    && rm_probability($detected['results'][0]['score']);

$en = 'The quick brown fox jumps over the lazy dog near the river bank.';
$zh = '这是一段用于语言检测的中文示例句子内容。';
$hi = 'Hi';
$text = $en . ' ' . $zh . ' ' . $hi;

$enEnd = rm_utf16_length($en);
$zhStart = $enEnd + 1;
$zhEnd = $zhStart + rm_utf16_length($zh);
$hiStart = $zhEnd + 1;
$hiEnd = rm_utf16_length($text);

$result = $lid->detectSentences($text, [
    ['start' => 0, 'end' => $enEnd],
    ['start' => $zhStart, 'end' => $zhEnd],
    ['start' => $hiStart, 'end' => $hiEnd],
], ['minLength' => 5]);

$sentences = $result['sentences'] ?? [];
$enRow = $sentences[0] ?? null;
$zhRow = $sentences[1] ?? null;
$hiRow = $sentences[2] ?? null;

$enPredicted = $enRow !== null && $enRow['status'] === 'predicted'
    && $enRow['language'] === 'en' && rm_probability($enRow['confidence']);
$zhPredicted = $zhRow !== null && $zhRow['status'] === 'predicted'
    && $zhRow['language'] === 'zh' && rm_probability($zhRow['confidence']);
$hiBelow = $hiRow !== null && $hiRow['status'] === 'below-min-length'
    && $hiRow['language'] === null && $hiRow['confidence'] === null;

// Spans are echoed back as the caller supplied them, sliced to the original text.
$spansOk = $enRow !== null && $zhRow !== null && $hiRow !== null
    && [$enRow['start'], $enRow['end']] === [0, $enEnd]
    && [$zhRow['start'], $zhRow['end']] === [$zhStart, $zhEnd]
    && [$hiRow['start'], $hiRow['end']] === [$hiStart, $hiEnd]
    && $enRow['text'] === $en && $zhRow['text'] === $zh && $hiRow['text'] === $hi;

$prov = $result['provenance'] ?? [];
$provDigest = isset($prov['modelArtifactDigest'])
    && preg_match('/^[0-9a-f]{64}$/', $prov['modelArtifactDigest']) === 1;
$provMeta = (int)($prov['minLength'] ?? 0) === 5
    && !empty($prov['graphemeRevision']) && ($prov['algorithm'] ?? null) === 'lid-v1';

echo 'detect=', $detectOk ? 'yes' : 'no', "\n";
echo 'enPredicted=', $enPredicted ? 'yes' : 'no', "\n";
echo 'zhPredicted=', $zhPredicted ? 'yes' : 'no', "\n";
echo 'hiBelow=', $hiBelow ? 'yes' : 'no', "\n";
echo 'spansOk=', $spansOk ? 'yes' : 'no', "\n";
echo 'provDigest=', $provDigest ? 'yes' : 'no', "\n";
echo 'provMeta=', $provMeta ? 'yes' : 'no', "\n";
?>
--EXPECT--
detect=yes
enPredicted=yes
zhPredicted=yes
hiBelow=yes
spansOk=yes
provDigest=yes
provMeta=yes
