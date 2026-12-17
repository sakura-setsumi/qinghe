$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Drawing
$base=(Get-Location).Path
$paths=Get-Content -Raw -Encoding utf8 paths.json|ConvertFrom-Json
function New-PlotPen($hex,$width){
 $pen=[Drawing.Pen]::new([Drawing.ColorTranslator]::FromHtml($hex),[float]$width)
 $pen.LineJoin='Round';$pen.StartCap='Round';$pen.EndCap='Round'
 return $pen
}
function Write-PlotLabel([string]$txt,[int]$x,[int]$y,[int]$size,[string]$color){
 $ft=[Drawing.Font]::new('Microsoft YaHei UI',$size,[Drawing.FontStyle]::Regular,[Drawing.GraphicsUnit]::Pixel)
 $br=[Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml($color))
 $g.DrawString($txt,$ft,$br,$x,$y)
 $br.Dispose();$ft.Dispose()
}
function Export-AngleCheck($id,$mode){
 $data=$paths.$id
 if($mode -eq "trial"){$data.model=$data.trial}
 $c=[Drawing.Bitmap]::new(840,956)
 $g=[Drawing.Graphics]::FromImage($c)
 $g.SmoothingMode='AntiAlias';$g.PixelOffsetMode='Half'
 $g.TextRenderingHint='AntiAliasGridFit'
 $g.Clear([Drawing.ColorTranslator]::FromHtml('#12181E'))
 $tag="$id-$mode"
 $bg=[Drawing.Image]::FromFile((Join-Path $base "$tag-blend.png"))
 $g.DrawImageUnscaled($bg,0,0);$bg.Dispose()
 $col=@{ref='#4DFFE4';model='#FFBF49'}
 foreach($pass in 0,1){foreach($source in 'model','ref'){
  $dx,$dy=0,0
  if($source -eq 'model' -and $mode -eq 'align'){$dx,$dy=$data.offset}
  foreach($group in 'eyes','nose','mouth','jaw'){
   foreach($row in $data.$source.$group){
    $dotted=$row.StartsWith('~')
    $coords=$row.TrimStart("~").Split(" ")
    $pts=[Drawing.PointF[]]@(for($j=0;$j -lt $coords.Count;$j+=2){[Drawing.PointF]::new(([float]$coords[$j]+$dx),([float]$coords[$j+1]+$dy))})
    $w=if($dotted){2.4}else{2.85}
    $p=if($pass -eq 0){[Drawing.Pen]::new([Drawing.Color]::FromArgb(147,10,14,20),[float]($w+1.9))}else{New-PlotPen $col[$source] $w}
    if($dotted){$p.DashPattern=[float[]]@(3.25,2.05)}
    $g.DrawCurve($p,$pts,[float].40)
    $p.Dispose()
   }
  }
 }}
 $text=if($mode -eq 'align'){'内眼角中点对齐'}elseif($mode -eq 'trial'){'试调机位'}else{'原位叠放'}
 $title=if($id -eq 'side'){'02   紫花侧脸'}else{'03   托腮正面'}
 Write-PlotLabel $title 20 893 21 '#FFFFFF'
 Write-PlotLabel $text 20 922 17 '#BFCAD4'
 foreach($v in @(@('ref',246,'参考图'),@('model',409,'V27'),@('ref',550,'边界估计'))){
  $src,$x,$label=$v
  $p=New-PlotPen $col[$src] 3.4
  if($x -eq 550){$p.Color=[Drawing.Color]::White;$p.DashPattern=[float[]]@(2.5,1.65)}
  $g.DrawLine($p,$x,918,($x+41),918);$p.Dispose()
  Write-PlotLabel $label ($x+53) 902 21 '#EFF4FA'
 }
 Write-PlotLabel '50%' 765 903 20 '#BDC9D1'
 $c.Save((Join-Path $base "$tag.png"),[Drawing.Imaging.ImageFormat]::Png);$g.Dispose();$c.Dispose()
}
foreach($id in 'side','front'){foreach($mode in 'align'){Export-AngleCheck $id $mode}}


