from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
import json
for a,f in [('T','artifacts/playfair-display/PlayfairDisplay_400Regular.ttf'),('S','dejavu/DejaVuSans.ttf')]:fm.registerFont(TTFont(a,'/usr/share/fonts/truetype/'+f))
import numpy as np,json
from reportlab.lib.utils import ImageReader
from PIL import Image
from io import BytesIO
def img(arr):
 b=BytesIO();Image.fromarray(arr.astype('uint8')).save(b,'PNG');b.seek(0);return ImageReader(b)
def tex(x,y,t,size=14,col='#183137',font='S'):
 c.setFillColor(col);c.setFont(font,size);c.drawString(x,860-y,t)
def box(x,y,w,h,col):
 c.setFillColor(col);c.rect(x,860-y-h,w,h,fill=1,stroke=0)
d=json.load(open('QAR-B01.json'));a=json.load(open('audit.json'))
c=Canvas('QAR-B01.pdf',pagesize=(1260,860));c.setTitle('Qaraqaşlı · QAR-B01 · Исследование каймы')
def head(num,name):
 box(0,0,1260,860,'#f7f2e7')
 tex(60,42,'C A R P E V O     /     Q U B A      •      QAR-B01      /     '+num,13,'#973e2b')
 tex(60,96,name,38,'#19363d','T')
 tex(60,828,'Фотооснова и контуры   ·   Urek Meniashvili   /   Wikimedia Commons   /   CC BY-SA 3.0     •     Адаптация Carpevo     •     Рабочая гипотеза',13)
 c.linkURL(d['credit'].split(', ')[-1],(60,20,520,50))
 c.linkURL('https://creativecommons.org/licenses/by-sa/3.0/',(523,20,650,50))
head('01','Qaraqaşlı   /   Широкая кайма')
tex(60,136,'Схема по верхней стороне. Сетка условная. Соответствие конкретной таблице Л. Керимова не установлено.',17)
for x in range(126):
 for y in range(56):
  box(64+x*9,195+y*9,9.1,9.1,d['palette'][int(d['rows'][y][x])])
c.setLineWidth(.36)
for i in range(127):
 c.setStrokeColor('#ffffff66' if i%7 else '#ffffffaa');c.line(64+9*i,665,64+9*i,161)
 if i%7==0:tex(64+9*i-6,185,str(i),10)
for i in range(57):
 c.setStrokeColor('#ffffff66' if i%7 else '#ffffffaa');c.line(64,665-i*9,1198,665-i*9)
 if i%7==0:tex(40,198+i*9,str(i),10)
for i,co in enumerate(d['palette']):
 box(64+191*i,734,33,23,co);tex(106+191*i,751,str(i)+'   '+co.upper(),13)
tex(64,792,'Координаты на границах клеток. Геометрический повтор 42 × 56. Полный цветовой цикл 126 × 56. Толстые деления через 7 клеток.',14)
c.showPage()
head('02','Проверка на правой стороне')
tex(60,139,'Второе окно справа. Для совмещения использовано первое. Цветовые классы схемы в этом примере не подгонялись.',16)
c.drawImage(img(np.load('obs1_1.npy')),60,860-444,550,550*56/126)
rgb=np.array([tuple(bytes.fromhex(s[1:])) for s in d['palette']])
m=np.array([[int(v) for v in r] for r in d['rows']])
c.drawImage(img(rgb[m]),650,860-444,550,550*56/126)
tex(60,184,'Замеры снимка в сетке 126 × 56',17)
tex(650,184,'Сборка из одной схемы',17)
tex(60,490,'Совпадение красной маски',23,'#973e2b','T')
for i,(name,item) in enumerate(zip(['Верх','Справа','Низ','Слева'],a)):
 v=np.mean([z['fixed'] for z in item['windows'][1:]],axis=0)
 tex(60,530+38*i,name,16);box(144,516+38*i,v[0]*392,17,'#a53b24');tex(480,530+38*i,('%.3f'%v[0]).replace('.',','),15)
tex(650,490,'Как читать результаты',23,'#973e2b','T')
for i,line in enumerate(['Верх использован для построения схемы. На каждой стороне','первое окно задаёт сдвиг. Остальные окна идут без доводки.','Красное на фото определено порогами R − G > 48 и G < 84.','Dice измеряет перекрытие двух красных масок. Значение 1','означает полное совпадение масок. Геометрию других','нитей, плотность и происхождение этот тест не подтверждает.']):
 tex(650,528+i*26,line,15)
tex(60,723,'На пяти проверочных окнах справа средний Dice равен 0,755. Доля совпавших цветовых классов по шести оттенкам — 54,9%.',16)
tex(60,758,'Слева виден больший сдвиг. Для дальнейшей сверки нужны отдельная привязка каждого повтора и самостоятельные схемы углов.',15)
c.showPage();c.save()
