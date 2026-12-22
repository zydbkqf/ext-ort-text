--TEST--
OnnxText: availableComponents / capabilities report compile-time backends and per-component/language/dimension states
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\OnnxText;

$components = OnnxText::availableComponents();
foreach (["tokenizers", "jieba", "fasttext"] as $must) {
    echo $must, ":", in_array($must, $components, true) ? "yes" : "no", "\n";
}

$cap = OnnxText::capabilities();
echo "componentCount: ", count($cap), "\n";

$status = [];
$indexRevisionNull = true;
$pendingKinds = [];
$verified = [];
$unverifiedCount = 0;
$inflectorAnalyze = [];
$inflectorGenerate = [];
$inflectorParadigm = [];

foreach ($cap as $c) {
    $status[$c["component"]] = $c["status"];
    if ($c["indexRevision"] !== null) $indexRevisionNull = false;
    foreach ($c["languages"] as $lang) {
        foreach ($lang["pending"] as $p) $pendingKinds[] = $p["kind"];
        foreach ($lang["dimensions"] as $d) {
            $label = $c["component"] . "/" . $lang["language"] . "/" . $d["dimension"];
            if ($d["verification"] === "verified") $verified[] = $label;
            elseif ($d["verification"] === "unverified") ++$unverifiedCount;
        }
        if ($c["component"] === "inflector" && $lang["language"] === "en") {
            $inflectorAnalyze = $lang["analyzeFeatures"];
            $inflectorGenerate = $lang["generateFeatures"];
            $inflectorParadigm = $lang["paradigmFeatures"];
        }
    }
}

echo "indexRevisionNull: ", var_export($indexRevisionNull, true), "\n";
echo "summarize: ", $status["summarize"], "\n";
echo "pendingKinds: ", implode(",", array_unique($pendingKinds)), "\n";
sort($verified);
echo "verified: ", implode(",", $verified), "\n";
echo "unverifiedCount: ", $unverifiedCount, "\n";
echo "inflectorAnalyze: ", implode(",", $inflectorAnalyze), "\n";
echo "inflectorGenerate: ", implode(",", $inflectorGenerate), "\n";
echo "inflectorParadigm: ", implode(",", $inflectorParadigm), "\n";

$assetsOf = function (string $component, string $lang) use ($cap): array {
    foreach ($cap as $c) {
        if ($c["component"] !== $component) continue;
        foreach ($c["languages"] as $l) {
            if ($l["language"] === $lang) return $l["assets"];
        }
    }
    return [];
};
$fmt = fn(array $assets): string => implode(",", array_map(
    fn($a) => $a["unit"] . "=" . implode("+", $a["serves"]), $assets
));
echo "completerUnits: ", $fmt($assetsOf("completer", "en")), "\n";
echo "spellZhUnits: ", $fmt($assetsOf("spell", "zh")), "\n";
echo "summarizeUnits: ", $fmt($assetsOf("summarize", "en")), "\n";
?>
--EXPECT--
tokenizers:yes
jieba:yes
fasttext:yes
componentCount: 10
indexRevisionNull: true
summarize: full
pendingKinds: host-supplied,not-implemented
verified: keyword/en/extract,segment/en/segment,summarize/en/extract
unverifiedCount: 11
inflectorAnalyze: Degree,Number,Person,Tense,VerbForm
inflectorGenerate: Degree,Number,Person,Tense,VerbForm
inflectorParadigm: 
completerUnits: completer-dict=suggest
spellZhUnits: dict-zh-confusion=check+suggest,dict-zh-pinyin=suggest
summarizeUnits: 
