import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi } from "vitest";
import App from "../App";
import { procedure, procedureId } from "./fixtures";

function setup() {
  const fetch=vi.fn(async(url,options={})=>{
    const path=new URL(url).pathname;
    let data;
    if(path.endsWith('/health'))data={backend:'ok',database:'ok'};
    else if(path==='/api/templates')data=[];
    else if(path.endsWith('/assistant/procedures'))data={items:[{id:procedureId,title:'Observed tool interaction',review_status:'reviewed'}],has_more:false};
    else if(path.endsWith('/assistant/chat'))data={answer:'Saved answer.',context_limited:!JSON.parse(options.body).procedure_id,retrieved_procedures:1,
      sources:[{procedure_id:procedureId,procedure_title:'Observed tool interaction',review_status:'reviewed',step_id:'step-1',step_number:1,start_time:0,end_time:1}]};
    else data=procedure();
    return {ok:true,status:200,json:async()=>structuredClone(data)};
  });
  vi.stubGlobal('fetch',fetch);
  return fetch;
}
function mount(path){return render(<MemoryRouter initialEntries={[path]}><App/></MemoryRouter>);}

describe('dedicated AI Assistant',()=>{
  it('adds navigation, defaults to all procedures and sends null scope',async()=>{
    const fetch=setup();const user=userEvent.setup();mount('/assistant');
    expect(screen.getByRole('heading',{name:'AI Assistant',exact:true})).toBeVisible();
    expect(within(screen.getByRole('navigation',{name:'Main navigation'})).getByRole('link',{name:'AI Assistant'})).toHaveAttribute('aria-current','page');
    await screen.findByRole('option',{name:'Observed tool interaction'});
    expect(screen.getByLabelText('Answer from')).toHaveValue('');
    await user.type(screen.getByLabelText('Your question'),'What tool is recorded?');
    await user.click(screen.getByRole('button',{name:'Ask'}));
    await screen.findByText('Saved answer.');
    const call=fetch.mock.calls.find(([url])=>url.endsWith('/assistant/chat'));
    expect(JSON.parse(call[1].body).procedure_id).toBeNull();
    expect(screen.getByRole('link',{name:/Observed tool interaction · Step 1/})).toHaveAttribute('href',`/procedures/${procedureId}#source-step-step-1`);
  });
  it('loads reviewer deep link, clears chat on source change and keeps no stored history',async()=>{
    const fetch=setup();const user=userEvent.setup();mount(`/assistant?procedure=${procedureId}`);
    await screen.findByRole('option',{name:'Observed tool interaction'});
    expect(screen.getByLabelText('Answer from')).toHaveValue(procedureId);
    await user.type(screen.getByLabelText('Your question'),'Explain step 1');
    await user.click(screen.getByRole('button',{name:'Ask'}));
    await screen.findByText('Saved answer.');
    const call=fetch.mock.calls.find(([url])=>url.endsWith('/assistant/chat'));
    expect(JSON.parse(call[1].body).procedure_id).toBe(procedureId);
    await user.selectOptions(screen.getByLabelText('Answer from'),'');
    expect(screen.queryByText('Saved answer.')).not.toBeInTheDocument();
    expect(sessionStorage.length).toBe(0);
  });
  it('reviewer has only the shortcut and source links reach the saved step',async()=>{
    setup();const user=userEvent.setup();mount(`/procedures/${procedureId}`);
    await screen.findByRole('heading',{name:'Observed tool interaction'});
    expect(screen.queryByLabelText('Your question')).not.toBeInTheDocument();
    const shortcut=screen.getByRole('link',{name:'Ask AI about this procedure'});
    expect(shortcut).toHaveAttribute('href',`/assistant?procedure=${procedureId}`);
    await user.click(shortcut);
    await screen.findByLabelText('Your question');
    await user.type(screen.getByLabelText('Your question'),'Explain step 1');
    await user.click(screen.getByRole('button',{name:'Ask'}));
    const source=await screen.findByRole('link',{name:/Observed tool interaction · Step 1/});
    await user.click(source);
    await screen.findByRole('heading',{name:'Step 1'});
    expect(document.getElementById('source-step-step-1')).toBeInTheDocument();
  });
  it('unavailable selected source stays scoped and cannot silently fall back to all',async()=>{
    const original=setup();
    vi.stubGlobal('fetch',vi.fn(async(url,options)=>new URL(url).pathname===`/api/procedures/${procedureId}`
      ? {ok:false,status:404,json:async()=>({detail:'Procedure not found'})}:original(url,options)));
    mount(`/assistant?procedure=${procedureId}`);
    expect(await screen.findByRole('alert')).toHaveTextContent('Procedure not found');
    expect(screen.getByLabelText('Answer from')).toHaveValue(procedureId);
    expect(screen.getByLabelText('Your question')).toBeDisabled();
  });
});
