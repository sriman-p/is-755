// Reusable live Artifact Session callback. Import inside the root chat's
// authorized artifact_session, then pass plain slide data and a bounded range.
// This module does not construct/export a standalone deck.
const BLUE = '#16516c', INK = '#172b38', GRAY = '#526571', PALE = '#eef4f7';

function text(slide, value, left, top, width, height, size=26, bold=false, color=INK) {
  const shape = slide.shapes.add({geometry:'textbox', position:{left,top,width,height},
    fill:'none', line:{fill:'none',width:0}});
  shape.text = String(value);
  shape.text.style = {fontFamily:'Arial',fontSize:size,bold,color};
  return shape;
}

function table(slide, data, top=166, height=420, left=72, width=1136) {
  const values = [data.headers, ...data.rows].map(row=>row.map(String));
  const widths = data.widths || Array(values[0].length).fill(1/values[0].length);
  const total = widths.reduce((a,b)=>a+b,0);
  const native = slide.tables.add({rows:values.length,columns:values[0].length,
    left,top,width,height,values,columnWidths:widths.map(x=>width*x/total)});
  for(let r=0;r<values.length;r++) for(let c=0;c<values[0].length;c++) {
    const cell=native.getCell(r,c);
    cell.fill = r===0 ? BLUE : r%2===1 ? PALE : '#ffffff';
    cell.text.style={fontFamily:'Arial',fontSize:data.fontSize || (values.length>10?17:20),bold:r===0,color:r===0?'#ffffff':INK};
  }
  native.borders.assign({fill:'#d7e2e8',width:.5,style:'solid'});
  return native;
}

export async function authorFinalSlides({presentation,input}) {
  const {slides,start=0,end=slides.length}=input;
  const existing=presentation.slides.items.length;
  // Spaces can initialize a new presentation with one empty slide. Reuse it
  // only after the caller has inspected/confirmed it and explicitly opts in.
  const reuseBlankCover = input.reuseBlankCover===true && start===0 && end===1 && existing===1;
  if(!reuseBlankCover && existing>=end) return {status:'already present',slideCount:existing};
  if(!reuseBlankCover && existing!==start) throw Error(`Expected ${start} existing slides, found ${existing}; inspect before retry.`);
  const ids=[];
  for(let i=start;i<end;i++) {
    const data=slides[i], slide=reuseBlankCover ? presentation.slides.getItem(0) : presentation.slides.add({width:1280,height:720});
    slide.background.fill='#ffffff';
    if(data.kind==='cover') {
      text(slide,data.title,78,112,1110,245,50,true,INK);
      text(slide,data.subtitle,82,405,1040,140,26,false,GRAY);
    } else {
      text(slide,data.title,72,48,1136,98,37,true,BLUE);
      if(data.kicker) text(slide,data.kicker,74,139,1120,40,21,false,GRAY);
      const top=data.kicker?193:168;
      if(data.kind==='table') {
        table(slide,data.table,top,data.tableHeight||405);
      } else if(data.kind==='two_tables') {
        data.tables.forEach((data,index)=>{
          const x=index===0?72:665;
          text(slide,data.title,x,top,543,52,25,true,BLUE);
          table(slide,data,top+65,355,x,543);
        });
      } else if(data.kind==='columns') {
        const cols=data.columns, gap=46, w=(1136-gap*(cols.length-1))/cols.length;
        cols.forEach((col,index)=>{
          const x=72+index*(w+gap);
          text(slide,col.title,x,top,w,70,28,true,BLUE);
          text(slide,col.body,x,top+84,w,335,col.fontSize||24,false,INK);
        });
      } else if(data.kind==='chart') {
        slide.charts.add(data.chart.type||'line',{
          position:{left:94,top,width:1080,height:420},categories:data.chart.categories,
          series:data.chart.series,title:data.chart.title||'',
          titleTextStyle:{fontFamily:'Arial',fontSize:22,color:INK},hasLegend:true,
          legend:{position:'bottom',textStyle:{fontFamily:'Arial',fontSize:18,color:INK}},
          xAxis:{title:data.chart.xTitle||'Observation gap (s)',textStyle:{fontFamily:'Arial',fontSize:18,color:GRAY}},
          yAxis:{title:data.chart.yTitle||'Position error (m)',numberFormatCode:'0.00',textStyle:{fontFamily:'Arial',fontSize:18,color:GRAY},majorGridlines:{fill:'#dce5ea',width:.5}},
          chartFill:'#ffffff',plotAreaFill:'#ffffff',lineOptions:{smooth:false},
        });
      } else if(data.kind==='image') {
        slide.images.add({path:data.path,position:{left:82,top,width:1116,height:385},fit:'contain',alt:data.alt||data.title});
        if(data.body) text(slide,data.body,82,top+399,1110,90,23,false,INK);
      } else if(data.kind==='finding') {
        text(slide,data.value,82,top+25,1100,105,66,true,BLUE);
        text(slide,data.body,82,top+159,1090,230,29,false,INK);
      } else {
        const paragraphs=data.paragraphs || [];
        const step=Math.min(140,440/Math.max(1,paragraphs.length));
        paragraphs.forEach((value,j)=>text(slide,value,82,top+j*step,1100,step-12,data.fontSize||28,false,INK));
      }
      if(data.footnote) text(slide,data.footnote,76,649,1125,42,16,false,GRAY);
      text(slide,String(i+1),1164,677,60,25,15,false,GRAY);
    }
    slide.speakerNotes.text=data.notes||'';
    ids.push(slide.toSnapshot().aid);
  }
  return {slideCount:presentation.slides.items.length,added:ids,start,end};
}

export async function refreshFinalNotes({presentation,input}) {
  if(presentation.slides.items.length!==input.slides.length) throw Error('Complete the intended slide count before refreshing notes.');
  for(let i=0;i<input.slides.length;i++) {
    presentation.slides.getItem(i).speakerNotes.text=input.slides[i].notes||'';
  }
  return {slides:presentation.slides.items.length,speakerNotesRefreshed:true};
}
