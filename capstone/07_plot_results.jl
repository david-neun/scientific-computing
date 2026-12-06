using Printf

"""Read the fixed, delimiter-free schema written by 07_run_experiments.jl."""
function read_experiment_csv(path)
    isfile(path) || error("Missing results file: $path")
    lines=readlines(path)
    isempty(lines) && error("Empty results file: $path")
    header=split(lines[1],',')
    length(unique(header))==length(header) || error("Duplicate CSV column name.")
    rows=Dict{String,String}[]
    for (i,line) in enumerate(lines[2:end])
        isempty(strip(line)) && continue
        fields=split(line,',')
        length(fields)==length(header) || error("Wrong number of fields on CSV line $(i+1).")
        push!(rows,Dict(string(k)=>string(v) for (k,v) in zip(header,fields)))
    end
    return rows
end

experiment_number(row,key)=parse(Float64,row[key])
experiment_label(row)=row["method"]=="LBFGS" ? "L-BFGS m="*row["m"] : row["method"]=="GD_Wolfe" ? "GD + Wolfe" : row["method"]
experiment_xml(value)=replace(string(value),"&"=>"&amp;","<"=>"&lt;",">"=>"&gt;","\""=>"&quot;")

function experiment_svg(path,rows;xkey,ykey,title,xlabel,ylabel,success_only=false,subtitle="")
    selected=filter(rows) do r
        x,y=experiment_number(r,xkey),experiment_number(r,ykey)
        isfinite(x) && isfinite(y) && x>0 && y>0
    end
    labels=unique(experiment_label.(selected))
    colors=["#687B91","#16806A","#B47913","#8455A0","#1F78AC","#C34D56","#596A2C"]
    # A method keeps its color even when a plot omits GD or some memory sizes.
    palette=Dict(zip(["GD + Wolfe","BFGS","L-BFGS m=1","L-BFGS m=3",
                      "L-BFGS m=5","L-BFGS m=10","L-BFGS m=20"],colors))
    eligible=filter(r->!success_only || r["known_minimum_reached"]=="true",selected)
    # Keep an informative artifact when a selected set has no successful values.
    open(path,"w") do io
        println(io,"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1120\" height=\"700\" viewBox=\"0 0 1120 700\">")
        println(io,"<rect width=\"1120\" height=\"700\" fill=\"white\"/>")
        println(io,"<g font-family=\"Arial,Helvetica,sans-serif\" fill=\"#20262B\">")
        println(io,"<text x=\"90\" y=\"40\" font-size=\"25\" font-weight=\"bold\">",experiment_xml(title),"</text>")
        println(io,"<text x=\"90\" y=\"70\" font-size=\"15\" fill=\"#53616C\">",experiment_xml(subtitle),"</text>")
        if isempty(eligible)
            println(io,"<text x=\"90\" y=\"150\" font-size=\"20\">No eligible values; inspect summary.csv statuses.</text></g></svg>")
            return
        end
        xs=experiment_number.(eligible,Ref(xkey)); ys=experiment_number.(eligible,Ref(ykey))
        xmin,xmax=extrema(log10.(xs)); ymin,ymax=extrema(log10.(ys))
        if xmin==xmax; xmin-=0.3; xmax+=0.3; end
        if ymin==ymax; ymin-=0.3; ymax+=0.3; end
        padx=0.06*(xmax-xmin); pady=0.10*(ymax-ymin)
        xmin-=padx; xmax+=padx; ymin-=pady; ymax+=pady
        xp=x->90+710*(log10(x)-xmin)/(xmax-xmin)
        yp=y->565-455*(log10(y)-ymin)/(ymax-ymin)
        for x in sort(unique(xs))
            px=xp(x)
            println(io,"<line x1=\"$px\" y1=\"110\" x2=\"$px\" y2=\"565\" stroke=\"#EDF0F2\"/>")
            println(io,"<text x=\"$px\" y=\"590\" font-size=\"13\" text-anchor=\"middle\">",@sprintf("%g",x),"</text>")
        end
        low,high=ceil(Int,ymin),floor(Int,ymax)
        yticks=low<=high ? [10.0^j for j in low:max(1,cld(high-low+1,7)):high] : [sqrt(minimum(ys)*maximum(ys))]
        for y in yticks
            py=yp(y)
            println(io,"<line x1=\"90\" y1=\"$py\" x2=\"800\" y2=\"$py\" stroke=\"#E1E5E8\"/>")
            println(io,"<text x=\"80\" y=\"$(py+4)\" font-size=\"13\" text-anchor=\"end\">",@sprintf("%g",y),"</text>")
        end
        println(io,"<path d=\"M90 110 V565 H800\" fill=\"none\" stroke=\"#56616A\"/>")
        println(io,"<text x=\"445\" y=\"625\" text-anchor=\"middle\" font-size=\"17\">",experiment_xml(xlabel)," (log scale)</text>")
        println(io,"<text transform=\"translate(24 337) rotate(-90)\" text-anchor=\"middle\" font-size=\"17\">",experiment_xml(ylabel)," (log scale)</text>")
        for (j,label) in enumerate(labels)
            color=get(palette,label,colors[mod1(j,length(colors))])
            group=sort(filter(r->experiment_label(r)==label,selected);by=r->experiment_number(r,xkey))
            previous=nothing
            for row in group
                good=row["known_minimum_reached"]=="true"
                if success_only && !good; previous=nothing; continue; end
                x,y=experiment_number(row,xkey),experiment_number(row,ykey)
                px,py=xp(x),yp(y)
                if good
                    if previous!==nothing
                        println(io,"<line x1=\"$(previous[1])\" y1=\"$(previous[2])\" x2=\"$px\" y2=\"$py\" stroke=\"$color\" stroke-width=\"2.4\"/>")
                    end
                    println(io,"<circle cx=\"$px\" cy=\"$py\" r=\"4.5\" fill=\"$color\"/>")
                    previous=(px,py)
                else
                    println(io,"<path d=\"M$(px-5) $(py-5) L$(px+5) $(py+5) M$(px-5) $(py+5) L$(px+5) $(py-5)\" stroke=\"$color\" stroke-width=\"2.5\"/>")
                    previous=nothing
                end
            end
            ly=135+30*(j-1)
            println(io,"<line x1=\"830\" y1=\"$ly\" x2=\"853\" y2=\"$ly\" stroke=\"$color\" stroke-width=\"3\"/>")
            println(io,"<text x=\"863\" y=\"$(ly+5)\" font-size=\"14\">",experiment_xml(label),"</text>")
        end
        caption=success_only ? "Only runs reaching the known minimum are plotted; inspect CSV for other outcomes." : "Circle: known minimum reached. Cross: not reached within this run. Errors without values are omitted."
        println(io,"<text x=\"90\" y=\"665\" font-size=\"13\" fill=\"#53616C\">",caption,"</text>")
        println(io,"</g></svg>")
    end
    return path
end

function plot_experiment_results(csv_path)
    rows=read_experiment_csv(csv_path)
    out=joinpath(dirname(abspath(csv_path)),"plots")
    mkpath(out)
    paths=String[]
    quadratic=filter(r->r["problem"]=="quadratic",rows)
    for n in sort(unique(experiment_number.(quadratic,Ref("n"))))
        group=filter(r->experiment_number(r,"n")==n,quadratic)
        length(unique(experiment_number.(group,Ref("kappa"))))>=2 || continue
        for (metric,label,successful) in (("iterations","Completed updates",false),("median_seconds","Median solve seconds",true),("f_calls","Objective evaluations",false))
            path=joinpath(out,"quadratic_$(metric)_n$(Int(n)).svg")
            experiment_svg(path,group;xkey="kappa",ykey=metric,title="Quadratic: $label versus condition number",
                xlabel="Condition number kappa",ylabel=label,success_only=successful,
                subtitle="n=$(Int(n)); same start, tolerance and line-search settings across methods")
            push!(paths,path)
        end
    end
    dimension=filter(r->experiment_number(r,"kappa")==100,quadratic)
    if length(unique(experiment_number.(dimension,Ref("n"))))>=2
        for (metric,label) in (("median_seconds","Median solve seconds"),("curvature_state_bytes","Stored curvature bytes"))
            group=metric=="curvature_state_bytes" ? filter(r->r["method"]!="GD_Wolfe",dimension) : dimension
            path=joinpath(out,"dimension_$(metric).svg")
            subtitle=metric=="curvature_state_bytes" ? "kappa=100; measured retained curvature state; excludes solver workspace and problem data" : "kappa=100; warmed-up solves; all methods use one BLAS thread"
            experiment_svg(path,group;xkey="n",ykey=metric,title="Quadratic: $label versus dimension",
                           xlabel="Dimension n",ylabel=label,success_only=true,subtitle)
            push!(paths,path)
        end
    end
    rosen=filter(r->r["problem"]=="chained_rosenbrock",rows)
    if !isempty(rosen)
        path=joinpath(out,"rosenbrock_iterations.svg")
        experiment_svg(path,rosen;xkey="n",ykey="iterations",title="Chained Rosenbrock: updates versus dimension",
            xlabel="Dimension n",ylabel="Completed updates",subtitle="Start: alternating -1.2 and 1; known minimum: all coordinates equal to 1")
        push!(paths,path)
    end
    return paths
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==1 || error("Usage: julia 07_plot_results.jl /absolute/path/to/summary.csv")
    println.(plot_experiment_results(expanduser(ARGS[1])))
end
